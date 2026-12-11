"""Evaluate saved best checkpoints on test split ONCE (--final path) with test_access.log."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.data import PneumoniaTensorDataset, build_transforms, load_split_tensors, preprocess_images  # noqa: E402
from p06.models import build_model  # noqa: E402
from p06.train import get_runtime_metadata, predict_logits, save_final_test_evaluation  # noqa: E402


def eval_neural_final(
    val_json_path: Path,
    data_path: Path,
    force_retest: bool = False,
) -> Dict[str, Any]:
    val_res = json.loads(val_json_path.read_text(encoding="utf-8"))
    exp_id = str(val_res["exp_id"])
    tag = str(val_res["result_tag"])
    domain = str(val_res["domain"])
    uses_unlabeled = bool(val_res.get("uses_unlabeled_pool", False))
    seed = int(val_res["seed"])
    cfg = dict(val_res["config"])
    classes = list(val_res["classes"])

    final_out = REPO_ROOT / "results" / "final" / domain / f"{tag}_seed{seed}.json"
    if final_out.is_file() and not force_retest:
        print(f"[SKIP] Already evaluated final: {final_out.relative_to(REPO_ROOT)}")
        return json.loads(final_out.read_text(encoding="utf-8"))

    ckpt_rel = val_res.get("best_checkpoint")
    if not ckpt_rel:
        raise FileNotFoundError(f"No best_checkpoint recorded in {val_json_path}")
    ckpt_path = REPO_ROOT / ckpt_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    arch = str(cfg["arch"])
    in_channels = int(cfg.get("in_channels", 1 if arch == "baseline_cnn" else 3))
    norm_mode = str(cfg.get("norm_mode", "medimeta" if arch == "baseline_cnn" else "imagenet"))
    preprocess_mode = str(cfg.get("preprocess", "raw"))

    model = build_model(
        arch=arch,
        num_classes=len(classes),
        in_channels=in_channels,
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        use_lora=bool(cfg.get("use_lora", False)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=float(cfg.get("lora_alpha", 16.0)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ckpt.get("backbone_unfrozen", False) and hasattr(model, "set_backbone_frozen"):
        model.set_backbone_frozen(False)
    model.load_state_dict(ckpt["model_state"])

    test_imgs, test_labels, _ = load_split_tensors(data_path, split="test")
    if preprocess_mode != "raw":
        test_imgs = preprocess_images(test_imgs, mode=preprocess_mode)
    eval_tf = build_transforms(aug_policy="none", in_channels=in_channels, norm_mode=norm_mode)
    test_ds = PneumoniaTensorDataset(test_imgs, test_labels, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    test_logits, test_y = predict_logits(model, test_loader, device=device, use_amp=use_amp)
    val_logits = np.asarray(val_res["val_logits"], dtype=np.float64)
    val_labels = np.asarray(val_res["val_labels"], dtype=np.int64)
    runtime_meta = get_runtime_metadata(REPO_ROOT)

    out = save_final_test_evaluation(
        exp_id=exp_id,
        tag=tag,
        domain=domain,
        uses_unlabeled_pool=uses_unlabeled,
        seed=seed,
        cfg=cfg,
        classes=classes,
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_y,
        repo_root=REPO_ROOT,
        runtime_meta=runtime_meta,
        force_retest=force_retest,
        reason="final evaluation from best val checkpoint",
    )
    print(f"[FINAL] {domain}/{tag}_seed{seed}: test macro_f1={out['test_metrics']['macro_f1']:.4f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data_medimeta")
    parser.add_argument("--tags", nargs="+", required=True, help="Result tags to evaluate on test")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--force-retest", action="store_true")
    args = parser.parse_args()

    data_path = REPO_ROOT / args.data_path
    for tag in args.tags:
        for seed in args.seeds:
            cand_a = REPO_ROOT / "results" / "domain_a" / f"{tag}_seed{seed}.json"
            cand_b = REPO_ROOT / "results" / "domain_b" / f"{tag}_seed{seed}.json"
            val_json = cand_a if cand_a.is_file() else cand_b
            if not val_json.is_file():
                print(f"[WARN] Missing val json for {tag} seed={seed}; skipping.")
                continue
            eval_neural_final(val_json, data_path=data_path, force_retest=args.force_retest)


if __name__ == "__main__":
    main()
