"""Unified experiment entry point: python -m p06.run --exp ... --seed ... --config ..."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from p06.features import run_linear_probe_experiment, run_x2_self_training_experiment
from p06.semisup import run_semisup_experiment
from p06.train import run_supervised_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in config {path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="CS320 P06 Experiment Runner")
    parser.add_argument("--exp", required=True, help="Experiment ID (e.g., E1, E6, X1, X2, X3)")
    parser.add_argument("--seed", type=int, required=True, help="Subset & RNG seed (42, 123, 2026)")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config")
    parser.add_argument("--data-path", default="data_medimeta", help="MedIMeta root directory")
    parser.add_argument("--resume", action="store_true", help="Resume from _last.pt checkpoint")
    parser.add_argument("--final", action="store_true", help="Evaluate test split ONCE and log access")
    parser.add_argument(
        "--force-retest",
        action="store_true",
        help="Explicitly allow overwriting an existing final test result",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_yaml(cfg_path)

    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = REPO_ROOT / data_path

    mode = str(cfg.get("mode", "supervised"))
    if mode == "supervised":
        res = run_supervised_experiment(
            exp_id=args.exp,
            seed=args.seed,
            cfg=cfg,
            data_path=data_path,
            repo_root=REPO_ROOT,
            resume=args.resume,
            final_eval=args.final,
            force_retest=args.force_retest,
        )
    elif mode == "linear_probe":
        res = run_linear_probe_experiment(
            exp_id=args.exp,
            seed=args.seed,
            cfg=cfg,
            data_path=data_path,
            repo_root=REPO_ROOT,
            final_eval=args.final,
            force_retest=args.force_retest,
        )
    elif mode == "x2_self_train":
        res = run_x2_self_training_experiment(
            exp_id=args.exp,
            seed=args.seed,
            cfg=cfg,
            data_path=data_path,
            repo_root=REPO_ROOT,
            final_eval=args.final,
            force_retest=args.force_retest,
        )
    elif mode == "semisup":
        res = run_semisup_experiment(
            exp_id=args.exp,
            seed=args.seed,
            cfg=cfg,
            data_path=data_path,
            repo_root=REPO_ROOT,
            resume=args.resume,
            final_eval=args.final,
            force_retest=args.force_retest,
        )
    else:
        raise ValueError(f"Unknown config mode: {mode!r}")

    vm = res["val_metrics"]
    print(
        f"[{args.exp} | domain={res.get('domain')} | seed={args.seed}] "
        f"val macro_f1={vm['macro_f1']:.4f}, bal_acc={vm['balanced_accuracy']:.4f}, "
        f"acc={vm['accuracy']:.4f}, ece={vm['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
