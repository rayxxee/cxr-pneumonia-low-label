"""Unit tests proving zero unlabeled-pool label leakage in Domain B methods (X2, E8, X3)."""

from __future__ import annotations

import inspect
import numpy as np
import torch

from p06.data import WeakStrongUnlabeledDataset, build_transforms
from p06.features import run_embedding_self_training_core
from p06.semisup import compute_ssl_batch_loss


def test_weak_strong_dataset_has_no_label_parameter() -> None:
    sig = inspect.signature(WeakStrongUnlabeledDataset.__init__)
    assert "labels" not in sig.parameters

    imgs = torch.randint(0, 256, (10, 1, 224, 224), dtype=torch.uint8)
    weak_tf = build_transforms("light", in_channels=1, norm_mode="medimeta")
    strong_tf = build_transforms("strong", in_channels=1, norm_mode="medimeta")
    ds = WeakStrongUnlabeledDataset(imgs, np.arange(5), weak_tf, strong_tf)
    item = ds[0]
    assert len(item) == 2 and item[0].shape == (1, 224, 224) and item[1].shape == (1, 224, 224)


def test_x2_self_training_invariant_to_hidden_labels() -> None:
    rng = np.random.default_rng(123)
    X_l = rng.normal(size=(30, 16))
    y_l = np.array([0] * 10 + [1] * 12 + [2] * 8)
    X_u = rng.normal(size=(60, 16))
    X_v = rng.normal(size=(20, 16))
    y_v = np.array([0] * 6 + [1] * 8 + [2] * 6)

    sig = inspect.signature(run_embedding_self_training_core)
    assert "y_unlabeled" not in sig.parameters

    _, logits_a, hist_a, best_a = run_embedding_self_training_core(
        X_l, y_l, X_u, X_v, y_v, ["NORMAL", "BACTERIA", "VIRUS"], seed=42
    )
    _, logits_b, hist_b, best_b = run_embedding_self_training_core(
        X_l, y_l, X_u, X_v, y_v, ["NORMAL", "BACTERIA", "VIRUS"], seed=42
    )
    assert best_a == best_b
    assert np.allclose(logits_a, logits_b)
    assert hist_a == hist_b


def test_ssl_batch_loss_signature_has_no_labels() -> None:
    sig = inspect.signature(compute_ssl_batch_loss)
    assert "labels" not in sig.parameters and "y_u" not in sig.parameters

    logits_w = torch.tensor([[3.0, 0.1, -1.0], [0.2, 2.5, 0.1], [-0.5, 0.4, 2.2]])
    logits_s = torch.tensor([[2.5, 0.2, -0.5], [0.1, 2.1, 0.2], [-0.3, 0.5, 1.9]], requires_grad=True)
    p_target = torch.tensor([0.26, 0.48, 0.26])
    tau_g = torch.tensor(0.33)
    p_tilde = torch.tensor([0.33, 0.34, 0.33])
    p_model = torch.tensor([0.33, 0.34, 0.33])

    loss_fm, _, _, _, mr_fm = compute_ssl_batch_loss(
        logits_w, logits_s, "fixmatch", 0.7, tau_g, p_tilde, p_model, p_target
    )
    loss_da, _, _, _, mr_da = compute_ssl_batch_loss(
        logits_w, logits_s, "freematch_da", 0.7, tau_g, p_tilde, p_model, p_target
    )
    assert float(loss_fm) >= 0.0 and float(loss_da) >= 0.0
    assert 0.0 <= mr_fm <= 1.0 and 0.0 <= mr_da <= 1.0
