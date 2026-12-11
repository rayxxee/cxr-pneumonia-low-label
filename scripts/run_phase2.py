"""Run Phase 2 baselines (E1 seed 42 and E0 seed 42) on Colab GPU and generate Phase 2 report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_manager import (  # noqa: E402
    bootstrap_remote,
    ensure_session,
    run_remote_job,
    stop_session,
)


def write_phase2_report(e1: dict, e0: dict) -> None:
    out_md = REPO_ROOT / "reports" / "phase_2_findings.md"
    e1_rt = e1["runtime"]
    e0_rt = e0["runtime"]
    e1_vm = e1["val_metrics"]
    e0_vm = e0["val_metrics"]
    e1_tm = e1["train_metrics"]
    e0_tm = e0["train_metrics"]

    # Measured compute estimate using real sec_per_epoch_mean
    e1_sec = float(e1_rt["total_train_sec"])
    e0_sec = float(e0_rt["total_train_sec"])

    lines = [
        "# Phase 2 Findings: Baseline CNN Sanity, Seed-42 Runs & Measured Compute Plan",
        "",
        f"- **GPU assigned on Colab:** `{e1_rt['gpu_name']}` (`{e1_rt['gpu_vram_gb']} GB` VRAM, CUDA `{e1_rt['cuda_version']}`, PyTorch `{e1_rt['torch_version']}`)",
        f"- **Artifacts:** `results/domain_a/E1_seed42.json`, `results/domain_a/E0_seed42.json`, `results/run_log.md`",
        "",
        "## 1. Phase 2 Seed-42 Validation Results (Domain A)",
        "",
        "| Run | Train N | Epochs (Best) | Sec / Epoch | Total Time (s) | Peak VRAM (MB) | Train Macro-F1 | Val Macro-F1 | Val Bal-Acc | Val Acc | Val ECE |",
        "|-----|--------:|--------------:|------------:|---------------:|---------------:|---------------:|-------------:|------------:|--------:|--------:|",
        f"| `E1` (B-25, 25% raw) | {e1['n_train_samples']} | {e1_rt['epochs_ran']} ({e1_rt['best_epoch']}) | {e1_rt['sec_per_epoch_mean']:.3f} | {e1_sec:.2f} | {e1_rt['peak_gpu_mem_mb']:.1f} | {e1_tm['macro_f1']:.4f} | {e1_vm['macro_f1']:.4f} | {e1_vm['balanced_accuracy']:.4f} | {e1_vm['accuracy']:.4f} | {e1_vm['ece']:.4f} |",
        f"| `E0` (B-100, 100% raw) | {e0['n_train_samples']} | {e0_rt['epochs_ran']} ({e0_rt['best_epoch']}) | {e0_rt['sec_per_epoch_mean']:.3f} | {e0_sec:.2f} | {e0_rt['peak_gpu_mem_mb']:.1f} | {e0_tm['macro_f1']:.4f} | {e0_vm['macro_f1']:.4f} | {e0_vm['balanced_accuracy']:.4f} | {e0_vm['accuracy']:.4f} | {e0_vm['ece']:.4f} |",
        "",
        "### Per-Class Validation F1 & Confusion Matrices (Seed 42)",
        "",
        "| Run | NORMAL F1 | BACTERIA F1 | VIRUS F1 | Val Confusion Matrix (rows=true NORMAL/BACTERIA/VIRUS) |",
        "|-----|----------:|------------:|---------:|----------------------------------------------------------|",
        f"| `E1` | {e1_vm['per_class']['NORMAL']['f1']:.4f} | {e1_vm['per_class']['BACTERIA']['f1']:.4f} | {e1_vm['per_class']['VIRUS']['f1']:.4f} | `{e1_vm['confusion_matrix']}` |",
        f"| `E0` | {e0_vm['per_class']['NORMAL']['f1']:.4f} | {e0_vm['per_class']['BACTERIA']['f1']:.4f} | {e0_vm['per_class']['VIRUS']['f1']:.4f} | `{e0_vm['confusion_matrix']}` |",
        "",
        "## 2. Measured Compute Throughput & Phase 3 Estimate",
        "",
        f"- **Measured baseline throughput on `{e1_rt['gpu_name']}`:** `E1` (1104 imgs) = `{e1_rt['sec_per_epoch_mean']:.3f} s/epoch` (`{e1_sec:.2f} s` total), `E0` (4415 imgs) = `{e0_rt['sec_per_epoch_mean']:.3f} s/epoch` (`{e0_sec:.2f} s` total).",
        "- **Phase 3 job budget:** Each 25% CNN fine-tune / SSL run executes on the same VM with AMP (`batch_size=32..64`), and foundation-model feature extraction (`rad_dino`, `dinov2_base`, `biomedclip`, `densenet121_in`) runs once per backbone+preprocess mode before fast CPU/GPU linear probing (`X1`, `X2`).",
        "- Exact per-run timings for all Phase 3 jobs are logged dynamically in `results/run_log.md` and each result JSON.",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Keep Colab session alive for immediate Phase 3")
    args = parser.parse_args()

    ensure_session()
    try:
        bootstrap_remote(upload_data=True, upload_code=True)
        e1 = run_remote_job("E1", 42, "configs/E1.yaml", "domain_a", "E1", download_ckpt=True)
        e0 = run_remote_job("E0", 42, "configs/E0.yaml", "domain_a", "E0", download_ckpt=True)
        write_phase2_report(e1, e0)
    finally:
        if not args.keep:
            stop_session()


if __name__ == "__main__":
    main()
