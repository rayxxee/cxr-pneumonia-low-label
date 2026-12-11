"""Grad-CAM tensor-hook attribution, border-mass quantification, and S1 deduplicated test check."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p06.metrics import compute_metrics
from p06.models import get_gradcam_target_layer


class TensorGradCAM:
    """Grad-CAM using forward activation capture + tensor register_hook (safe with ReLU)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._acts: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self._acts = out
        if out.requires_grad:
            out.register_hook(self._on_grad)

    def _on_grad(self, grad: torch.Tensor) -> None:
        self._grads = grad

    def remove(self) -> None:
        self._fwd_handle.remove()

    def generate(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized [H, W] Grad-CAM heatmap in [0, 1], predicted class, and probs."""
        self.model.eval()
        self._acts = None
        self._grads = None

        x_in = x.detach().clone().requires_grad_(True)
        logits = self.model(x_in)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        pred_cls = int(np.argmax(probs))
        cls_idx = pred_cls if target_class is None else int(target_class)

        self.model.zero_grad(set_to_none=True)
        score = logits[0, cls_idx]
        score.backward()

        if self._acts is None or self._grads is None:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        acts = self._acts.detach()[0]
        grads = self._grads.detach()[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * acts, dim=0)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        cam_np = cam.cpu().numpy()
        max_v = float(cam_np.max())
        if max_v > 1e-8:
            cam_np = cam_np / max_v
        return cam_np.astype(np.float32), pred_cls, probs


def border_mass_score(cam_2d: np.ndarray, margin_frac: float = 0.10) -> float:
    """Fraction of total Grad-CAM activation energy falling inside the outer frame."""
    h, w = cam_2d.shape
    mh = max(1, int(round(h * margin_frac)))
    mw = max(1, int(round(w * margin_frac)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:mh, :] = True
    mask[-mh:, :] = True
    mask[:, :mw] = True
    mask[:, -mw:] = True

    total = float(np.sum(cam_2d))
    if total <= 1e-12:
        return 0.0
    return float(np.sum(cam_2d[mask]) / total)


def compute_gradcam_border_stats(
    model: nn.Module,
    arch: str,
    images_tensor: torch.Tensor,
    labels: np.ndarray,
    classes: Sequence[str],
    device: torch.device,
    max_samples: Optional[int] = None,
    margin_frac: float = 0.10,
) -> Dict[str, Any]:
    """Compute Grad-CAM border-mass scores by class and for correct vs incorrect predictions."""
    target_layer = get_gradcam_target_layer(model, arch)
    cam_engine = TensorGradCAM(model, target_layer)

    n = len(labels) if max_samples is None else min(len(labels), int(max_samples))
    by_class: Dict[int, List[float]] = {c: [] for c in range(len(classes))}
    correct_vals: List[float] = []
    incorrect_vals: List[float] = []

    try:
        for i in range(n):
            x = images_tensor[i : i + 1].to(device)
            cam_map, pred_cls, _ = cam_engine.generate(x)
            bm = border_mass_score(cam_map, margin_frac=margin_frac)
            y_true = int(labels[i])
            by_class[y_true].append(bm)
            if pred_cls == y_true:
                correct_vals.append(bm)
            else:
                incorrect_vals.append(bm)
    finally:
        cam_engine.remove()

    all_vals = correct_vals + incorrect_vals
    return {
        "n_evaluated": n,
        "margin_frac": margin_frac,
        "overall_mean": float(np.mean(all_vals)) if all_vals else 0.0,
        "overall_std": float(np.std(all_vals)) if all_vals else 0.0,
        "correct_mean": float(np.mean(correct_vals)) if correct_vals else None,
        "correct_n": len(correct_vals),
        "incorrect_mean": float(np.mean(incorrect_vals)) if incorrect_vals else None,
        "incorrect_n": len(incorrect_vals),
        "by_class": {
            str(classes[c]): {
                "mean": float(np.mean(vals)) if vals else 0.0,
                "std": float(np.std(vals)) if vals else 0.0,
                "n": len(vals),
            }
            for c, vals in by_class.items()
        },
    }


def compute_dedup_test_keep_mask(
    train_imgs_u8: np.ndarray,
    val_imgs_u8: np.ndarray,
    test_imgs_u8: np.ndarray,
    phash_threshold: int = 2,
) -> np.ndarray:
    """Identify test indices NOT near-duplicate (SHA-256 or pHash <= 2) to train/val or prior test."""
    import hashlib
    import imagehash
    from PIL import Image

    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _to_u64(arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(arr), dtype=np.uint64)
        for i in range(len(arr)):
            ih = imagehash.phash(Image.fromarray(arr[i], mode="L"), hash_size=8)
            packed = np.packbits(ih.hash.astype(np.uint8).reshape(-1))
            out[i] = np.frombuffer(packed.tobytes(), dtype=">u8")[0]
        return out

    seen_sha = {hashlib.sha256(im.tobytes()).hexdigest() for im in train_imgs_u8}
    seen_sha |= {hashlib.sha256(im.tobytes()).hexdigest() for im in val_imgs_u8}

    ref_phash = np.concatenate([_to_u64(train_imgs_u8), _to_u64(val_imgs_u8)])
    ref_bytes = ref_phash.view(np.uint8).reshape(len(ref_phash), 8)

    test_phash = _to_u64(test_imgs_u8)
    test_bytes = test_phash.view(np.uint8).reshape(len(test_phash), 8)

    keep = np.ones(len(test_imgs_u8), dtype=bool)
    for i in range(len(test_imgs_u8)):
        sha = hashlib.sha256(test_imgs_u8[i].tobytes()).hexdigest()
        if sha in seen_sha:
            keep[i] = False
            continue
        xor = test_bytes[i : i + 1, None, :] ^ ref_bytes[None, :, :]
        d_min = int(pop_lut[xor].sum(axis=2).min())
        if d_min <= phash_threshold:
            keep[i] = False
            continue
        # Also remove within-test exact/near duplicates (keep first occurrence)
        seen_sha.add(sha)
        ref_bytes = np.vstack([ref_bytes, test_bytes[i : i + 1]])

    return keep


def evaluate_posthoc_dedup(
    final_payload: Dict[str, Any],
    keep_mask: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate S1 deduplicated-test sensitivity on already-saved --final predictions."""
    y_true = np.asarray(final_payload["test_labels"], dtype=np.int64)[keep_mask]
    probs = np.asarray(final_payload["test_probs"], dtype=np.float64)[keep_mask]
    classes = list(final_payload["classes"])
    return {
        "n_kept": int(np.sum(keep_mask)),
        "n_removed": int(np.sum(~keep_mask)),
        "metrics": compute_metrics(y_true, probs, classes),
    }
