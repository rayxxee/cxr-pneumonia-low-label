"""Smoke test verifying demo/app.py loads a trained checkpoint and produces Grad-CAM output."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from demo.app import DISCLAIMER_TEXT, load_demo_model, predict_with_gradcam
from p06.data import load_split_tensors

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_demo_smoke_inference_and_gradcam(tmp_path: Path) -> None:
    assert "NOT A MEDICAL DEVICE" in DISCLAIMER_TEXT
    model, meta, device = load_demo_model(preferred_tag="E7", seed=42)
    imgs, _, classes = load_split_tensors(REPO_ROOT / "data_medimeta", split="val")
    pil = Image.fromarray(imgs[0, 0].numpy(), mode="L")
    probs, overlay, bm = predict_with_gradcam(pil, model, meta, device)

    assert set(probs.keys()) == set(classes)
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert overlay.size == (224, 224)
    assert 0.0 <= bm <= 1.0
