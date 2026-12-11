"""CS320 P06 Interactive Demo: 3-class Pediatric CXR Prediction + Grad-CAM Overlay.

DISCLAIMER: Course project demonstration only. NOT a medical device.
Do not use for clinical diagnosis or patient management.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.analysis import TensorGradCAM, border_mass_score  # noqa: E402
from p06.data import build_transforms, load_split_tensors, preprocess_images  # noqa: E402
from p06.models import build_model, get_gradcam_target_layer  # noqa: E402

DISCLAIMER_TEXT = (
    "COURSE PROJECT DEMONSTRATION (CS320 P06) — NOT A MEDICAL DEVICE. "
    "Predictions and Grad-CAM heatmaps are for academic error analysis only and must NOT be used for clinical decisions."
)


def load_demo_model(
    preferred_tag: str = "E7",
    seed: int = 42,
) -> Tuple[torch.nn.Module, Dict[str, Any], torch.device]:
    """Load trained repository checkpoint and its metadata."""
    val_json = REPO_ROOT / "results" / "domain_a" / f"{preferred_tag}_seed{seed}.json"
    if not val_json.is_file():
        val_json = REPO_ROOT / "results" / "domain_a" / f"E1_seed{seed}.json"
    if not val_json.is_file():
        raise FileNotFoundError("No trained checkpoint JSON found in results/domain_a/.")

    meta = json.loads(val_json.read_text(encoding="utf-8"))
    cfg = meta["config"]
    ckpt_path = REPO_ROOT / meta["best_checkpoint"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

    device = torch.device("cpu")
    arch = str(cfg["arch"])
    in_ch = int(cfg.get("in_channels", 1 if arch == "baseline_cnn" else 3))
    model = build_model(arch=arch, num_classes=len(meta["classes"]), in_channels=in_ch).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta, device


def predict_with_gradcam(
    pil_image: Image.Image,
    model: torch.nn.Module,
    meta: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, float], Image.Image, float]:
    """Run single-image inference + Grad-CAM overlay using a trained repo checkpoint."""
    cfg = meta["config"]
    classes = list(meta["classes"])
    arch = str(cfg["arch"])
    in_ch = int(cfg.get("in_channels", 1 if arch == "baseline_cnn" else 3))
    norm_mode = str(cfg.get("norm_mode", "medimeta" if arch == "baseline_cnn" else "imagenet"))
    pre = str(cfg.get("preprocess", "raw"))
    temp = float(meta.get("val_temperature", 1.0))

    gray = pil_image.convert("L").resize((224, 224), resample=Image.Resampling.BILINEAR)
    arr_u8 = torch.from_numpy(np.array(gray, dtype=np.uint8)).unsqueeze(0).unsqueeze(0)
    if pre != "raw":
        arr_u8 = preprocess_images(arr_u8, mode=pre)

    tf = build_transforms("none", in_channels=in_ch, norm_mode=norm_mode)
    x = tf(arr_u8[0]).unsqueeze(0).to(device)

    cam_eng = TensorGradCAM(model, get_gradcam_target_layer(model, arch))
    try:
        heatmap, pred_cls, _ = cam_eng.generate(x)
    finally:
        cam_eng.remove()

    with torch.no_grad():
        logits = model(x)[0] / temp
        probs = torch.softmax(logits, dim=0).cpu().numpy()

    prob_dict = {cls: float(probs[i]) for i, cls in enumerate(classes)}
    bm = border_mass_score(heatmap, margin_frac=0.10)

    base_rgb = np.stack([arr_u8[0, 0].numpy()] * 3, axis=-1).astype(np.float32) / 255.0
    jet_rgb = matplotlib.colormaps["jet"](heatmap)[..., :3].astype(np.float32)
    overlay = np.clip(0.58 * base_rgb + 0.42 * jet_rgb, 0.0, 1.0)
    overlay_pil = Image.fromarray((overlay * 255.0).round().astype(np.uint8))
    return prob_dict, overlay_pil, bm


def main() -> None:
    parser = argparse.ArgumentParser(description="CS320 P06 Demo")
    parser.add_argument("--tag", default="E7", help="Trained model tag (e.g. E7 or E1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Run smoke test on a test-set image and exit")
    args = parser.parse_args()

    model, meta, device = load_demo_model(preferred_tag=args.tag, seed=args.seed)
    if args.smoke:
        imgs, labels, classes = load_split_tensors(REPO_ROOT / "data_medimeta", split="test")
        pil = Image.fromarray(imgs[0, 0].numpy(), mode="L")
        probs, overlay, bm = predict_with_gradcam(pil, model, meta, device)
        out_img = REPO_ROOT / "demo" / "smoke_overlay.png"
        overlay.save(out_img)
        print(DISCLAIMER_TEXT)
        print(f"True={classes[int(labels[0])]} | Probs={probs} | BorderMass={bm:.3f} | Saved={out_img}")
        return

    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Install gradio (`pip install gradio`) for web UI, or run with `--smoke`."
        ) from exc

    def _infer(img: Image.Image):
        probs, overlay, bm = predict_with_gradcam(img, model, meta, device)
        return probs, overlay, f"Outer-10% Grad-CAM border mass: {bm:.3f}\n\n{DISCLAIMER_TEXT}"

    iface = gr.Interface(
        fn=_infer,
        inputs=gr.Image(type="pil", label="Chest X-Ray Input"),
        outputs=[
            gr.Label(num_top_classes=3, label="Class Probabilities (Temp-Scaled)"),
            gr.Image(type="pil", label="Grad-CAM Overlay"),
            gr.Textbox(label="Diagnostics & Disclaimer"),
        ],
        title=f"CS320 P06 Pediatric Pneumonia Classifier ({meta['result_tag']} seed={args.seed})",
        description=DISCLAIMER_TEXT,
    )
    iface.launch()


if __name__ == "__main__":
    main()
