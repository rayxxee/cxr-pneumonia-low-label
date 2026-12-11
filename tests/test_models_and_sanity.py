"""Sanity checks: BaselineCNN architecture, tiny-batch overfit, BN eval freeze, and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from p06.analysis import TensorGradCAM, border_mass_score
from p06.data import (
    PneumoniaTensorDataset,
    build_transforms,
    load_split_tensors,
    preprocess_images,
)
from p06.metrics import compute_metrics, softmax_np
from p06.models import BaselineCNN, PretrainedClassifier, get_gradcam_target_layer

REPO_ROOT = Path(__file__).resolve().parents[1]
MEDIMETA_ROOT = REPO_ROOT / "data_medimeta"


def test_baseline_cnn_architecture_matches_proposal() -> None:
    model = BaselineCNN(num_classes=3, in_channels=1)
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert [(c.in_channels, c.out_channels, c.kernel_size, c.padding) for c in convs] == [
        (1, 32, (3, 3), (1, 1)),
        (32, 64, (3, 3), (1, 1)),
        (64, 128, (3, 3), (1, 1)),
    ]
    assert isinstance(model.gap, nn.AdaptiveAvgPool2d)
    assert model.classifier.in_features == 128 and model.classifier.out_features == 3


def test_tiny_batch_overfit_and_gradcam() -> None:
    torch.manual_seed(42)
    imgs, labels, classes = load_split_tensors(MEDIMETA_ROOT, split="train")
    tf = build_transforms(aug_policy="none", in_channels=1, norm_mode="medimeta")

    # Pick 9 balanced samples (3 per class)
    idx_list = []
    for c in range(3):
        idx_list.extend(np.flatnonzero(labels == c)[:3].tolist())
    idx = np.array(idx_list, dtype=np.int64)

    ds = PneumoniaTensorDataset(imgs, labels, transform=tf, indices=idx)
    loader = DataLoader(ds, batch_size=9, shuffle=False)
    x_batch, y_batch = next(iter(loader))

    # Input normalization check: medimeta mean=0.5, std=0.5 -> values in [-1, 1]
    assert x_batch.shape == (9, 1, 224, 224)
    assert float(x_batch.min()) >= -1.01 and float(x_batch.max()) <= 1.01

    model = BaselineCNN(num_classes=3, in_channels=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()

    model.train()
    loss_val = 999.0
    for _ in range(85):
        opt.zero_grad()
        loss = crit(model(x_batch), y_batch)
        loss.backward()
        opt.step()
        loss_val = float(loss.item())

    assert loss_val < 0.15

    cam = TensorGradCAM(model, get_gradcam_target_layer(model, "baseline_cnn"))
    heat, pred_cls, probs = cam.generate(x_batch[:1])
    cam.remove()
    assert heat.shape == (224, 224)
    assert 0.0 <= float(heat.min()) <= float(heat.max()) <= 1.0001
    assert 0 <= pred_cls < 3 and np.isclose(probs.sum(), 1.0, atol=1e-4)
    bm = border_mass_score(heat)
    assert 0.0 <= bm <= 1.0


def test_shuffled_labels_stay_near_chance() -> None:
    rng = np.random.default_rng(99)
    torch.manual_seed(99)
    imgs_tr, lbl_tr, classes = load_split_tensors(MEDIMETA_ROOT, split="train")
    imgs_va, lbl_va, _ = load_split_tensors(MEDIMETA_ROOT, split="val")
    tf = build_transforms(aug_policy="none", in_channels=1, norm_mode="medimeta")

    tr_idx = np.concatenate([np.flatnonzero(lbl_tr == c)[:40] for c in range(3)])
    va_idx = np.concatenate([np.flatnonzero(lbl_va == c)[:30] for c in range(3)])
    shuffled = rng.permutation(lbl_tr[tr_idx])
    lbl_tr_shuf = lbl_tr.copy()
    lbl_tr_shuf[tr_idx] = shuffled

    tr_loader = DataLoader(PneumoniaTensorDataset(imgs_tr, lbl_tr_shuf, transform=tf, indices=tr_idx), batch_size=32, shuffle=True)
    va_loader = DataLoader(PneumoniaTensorDataset(imgs_va, lbl_va, transform=tf, indices=va_idx), batch_size=64, shuffle=False)

    model = BaselineCNN(num_classes=3, in_channels=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    model.train()
    for _ in range(3):
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(xb) for xb, _ in va_loader], dim=0).numpy()
    m = compute_metrics(lbl_va[va_idx], softmax_np(logits), classes)
    assert m["macro_f1"] < 0.45


def test_frozen_backbone_keeps_batchnorm_eval() -> None:
    model = PretrainedClassifier("resnet18", num_classes=3, freeze_backbone=True)
    model.train()
    for m in model.backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert not m.training
    for p in model.backbone.parameters():
        assert not p.requires_grad
    for p in model.head.parameters():
        assert p.requires_grad


def test_preprocessing_modes_preserve_shape_and_dtype() -> None:
    imgs, _, _ = load_split_tensors(MEDIMETA_ROOT, split="val")
    sample = imgs[:4]
    trimmed = preprocess_images(sample, mode="letterbox_trim")
    normed = preprocess_images(sample, mode="intensity_norm")
    assert trimmed.shape == sample.shape and trimmed.dtype == torch.uint8
    assert normed.shape == sample.shape and normed.dtype == torch.uint8
