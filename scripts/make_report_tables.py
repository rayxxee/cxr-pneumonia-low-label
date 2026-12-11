"""Generate all report tables strictly from results/**/*.json (zero hand-typed metrics)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.analysis import compute_dedup_test_keep_mask, evaluate_posthoc_dedup  # noqa: E402
from p06.data import SEEDS, load_split_tensors  # noqa: E402
from p06.metrics import paired_bootstrap_macro_f1  # noqa: E402


def _load_runs(folder: Path) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not folder.is_dir():
        return grouped
    for p in sorted(folder.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        grouped[str(data["result_tag"])].append(data)
    for k in grouped:
        grouped[k].sort(key=lambda d: int(d["seed"]))
    return grouped


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _fmt_ms(vals: List[float]) -> str:
    m, s = _mean_std(vals)
    return f"{m:.4f} ± {s:.4f}" if len(vals) > 1 else f"{m:.4f}"


def _aggregate_final(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    val_f1s = [r["val_metrics"]["macro_f1"] for r in runs]
    test_f1s = [r["test_metrics"]["macro_f1"] for r in runs]
    test_bacc = [r["test_metrics"]["balanced_accuracy"] for r in runs]
    test_acc = [r["test_metrics"]["accuracy"] for r in runs]
    test_auroc = [r["test_metrics"]["auroc_ovr"] for r in runs]
    test_ece_raw = [r["test_metrics"]["ece"] for r in runs]
    test_ece_cal = [r["test_metrics_calibrated"]["ece"] for r in runs]
    temps = [r["val_temperature"] for r in runs]

    classes = list(runs[0]["classes"])
    per_cls_f1 = {
        c: [r["test_metrics"]["per_class"][c]["f1"] for r in runs] for c in classes
    }
    return {
        "n_seeds": len(runs),
        "seeds": [int(r["seed"]) for r in runs],
        "domain": runs[0]["domain"],
        "uses_unlabeled_pool": bool(runs[0].get("uses_unlabeled_pool", False)),
        "val_macro_f1": _mean_std(val_f1s),
        "test_macro_f1": _mean_std(test_f1s),
        "test_balanced_accuracy": _mean_std(test_bacc),
        "test_accuracy": _mean_std(test_acc),
        "test_auroc_ovr": _mean_std(test_auroc),
        "test_ece_raw": _mean_std(test_ece_raw),
        "test_ece_calibrated": _mean_std(test_ece_cal),
        "temperature_mean": float(np.mean(temps)),
        "per_class_f1": {c: _mean_std(per_cls_f1[c]) for c in classes},
        "raw_lists": {
            "val_macro_f1": val_f1s,
            "test_macro_f1": test_f1s,
            "test_balanced_accuracy": test_bacc,
            "test_accuracy": test_acc,
            "test_auroc_ovr": test_auroc,
            "test_ece_raw": test_ece_raw,
            "test_ece_calibrated": test_ece_cal,
            "per_class_f1": per_cls_f1,
        },
        "seed42_bootstrap_ci": next(
            (r["test_bootstrap_macro_f1"] for r in runs if int(r["seed"]) == 42),
            runs[0]["test_bootstrap_macro_f1"],
        ),
    }


def main() -> None:
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    final_a = _load_runs(REPO_ROOT / "results" / "final" / "domain_a")
    final_b = _load_runs(REPO_ROOT / "results" / "final" / "domain_b")
    val_b = _load_runs(REPO_ROOT / "results" / "domain_b")

    # 1. Domain A Table
    domain_a_order = [
        "E1", "E0", "E2", "E3", "E4", "E5", "E6", "E7", "A4_lora_raddino",
        "X1_rad_dino", "X1_rad_dino_trim", "X1_rad_dino_norm", "X1_dinov2", "X1_biomedclip", "X1_densenet121",
    ]
    rows_a = [
        "# Domain A Results (Strictly Supervised 25% Labels + 100% Reference `E0`)",
        "",
        "Generated strictly from `results/final/domain_a/*.json` (mean ± std across 3 seeds `42, 123, 2026`).",
        "",
        "| Exp | Seeds | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc | Test Acc | Test AUROC | NORMAL F1 | BACTERIA F1 | VIRUS F1 | ECE (Raw -> Cal) |",
        "|-----|------:|-------------:|--------------:|-------------:|---------:|-----------:|----------:|------------:|---------:|-----------------:|",
    ]
    summary_json: Dict[str, Any] = {"domain_a": {}, "domain_b": {}, "paired_bootstrap": {}, "dedup_sensitivity": {}, "e10": {}}

    for tag in domain_a_order:
        if tag not in final_a:
            continue
        agg = _aggregate_final(final_a[tag])
        summary_json["domain_a"][tag] = agg
        rl = agg["raw_lists"]
        pc = rl["per_class_f1"]
        rows_a.append(
            f"| `{tag}` | {agg['n_seeds']} | {_fmt_ms(rl['val_macro_f1'])} | {_fmt_ms(rl['test_macro_f1'])} | "
            f"{_fmt_ms(rl['test_balanced_accuracy'])} | {_fmt_ms(rl['test_accuracy'])} | {_fmt_ms(rl['test_auroc_ovr'])} | "
            f"{_fmt_ms(pc['NORMAL'])} | {_fmt_ms(pc['BACTERIA'])} | {_fmt_ms(pc['VIRUS'])} | "
            f"{_fmt_ms(rl['test_ece_raw'])} -> {_fmt_ms(rl['test_ece_calibrated'])} |"
        )
    (reports_dir / "tables_domain_a.md").write_text("\n".join(rows_a) + "\n", encoding="utf-8")

    # 2. Domain B Table (Separate 75% Unlabeled Pool)
    domain_b_order = ["X2_rad_dino", "X2_rad_dino_trim", "X2_biomedclip", "E8_pl", "E8_fm", "X3_freematch_da"]
    rows_b = [
        "# Domain B Results (Separate Track: 25% Labeled + 75% Unlabeled Pool)",
        "",
        "Generated strictly from `results/final/domain_b/*.json` and `results/domain_b/*.json`.",
        "Unlabeled 75% labels were never used in training, thresholds, or selection.",
        "",
        "| Exp | Seeds | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc | Test Acc | Test AUROC | NORMAL F1 | BACTERIA F1 | VIRUS F1 | ECE (Raw -> Cal) |",
        "|-----|------:|-------------:|--------------:|-------------:|---------:|-----------:|----------:|------------:|---------:|-----------------:|",
    ]
    for tag in domain_b_order:
        if tag not in final_b:
            continue
        agg = _aggregate_final(final_b[tag])
        summary_json["domain_b"][tag] = agg
        rl = agg["raw_lists"]
        pc = rl["per_class_f1"]
        rows_b.append(
            f"| `{tag}` | {agg['n_seeds']} | {_fmt_ms(rl['val_macro_f1'])} | {_fmt_ms(rl['test_macro_f1'])} | "
            f"{_fmt_ms(rl['test_balanced_accuracy'])} | {_fmt_ms(rl['test_accuracy'])} | {_fmt_ms(rl['test_auroc_ovr'])} | "
            f"{_fmt_ms(pc['NORMAL'])} | {_fmt_ms(pc['BACTERIA'])} | {_fmt_ms(pc['VIRUS'])} | "
            f"{_fmt_ms(rl['test_ece_raw'])} -> {_fmt_ms(rl['test_ece_calibrated'])} |"
        )

    rows_b.extend([
        "",
        "### Domain B Pseudo-Label Diagnostics (Hidden Labels Used Read-Only for Reporting)",
        "",
        "| Exp | Seed | Final/Best Mask Rate | Final/Best Pseudo-Acc | Pred Hist (N/B/V) | B->V / V->B Errors |",
        "|-----|-----:|---------------------:|-----------------------:|-------------------|-------------------:|",
    ])
    for tag in domain_b_order:
        for r in val_b.get(tag, []):
            diags = r.get("pseudo_label_diagnostics_hidden_eval_only", [])
            if not diags:
                continue
            last_d = diags[-1]
            mr = last_d.get("mask_rate")
            pa = last_d.get("pseudo_acc")
            h = last_d.get("pred_class_hist", {})
            rows_b.append(
                f"| `{tag}` | {r['seed']} | {mr:.3f} | "
                + (f"{pa:.4f}" if pa is not None else "n/a")
                + f" | {h.get('NORMAL', 0)}/{h.get('BACTERIA', 0)}/{h.get('VIRUS', 0)} | "
                f"{last_d.get('bacteria_as_virus', 0)} / {last_d.get('virus_as_bacteria', 0)} |"
            )

    (reports_dir / "tables_domain_b.md").write_text("\n".join(rows_b) + "\n", encoding="utf-8")

    # 3. Paired Bootstrap on Test Set (pooled across available seeds + seed 42)
    all_final = {**final_a, **final_b}
    # Determine top X1 on val
    x1_candidates = [t for t in final_a if t.startswith("X1_")]
    best_x1 = max(x1_candidates, key=lambda t: _aggregate_final(final_a[t])["val_macro_f1"][0]) if x1_candidates else None

    pairs = [("E1", "E7")]
    if best_x1:
        pairs.extend([("E1", best_x1), ("E7", best_x1)])
    if "A4_lora_raddino" in all_final:
        pairs.append(("E7", "A4_lora_raddino"))
    if "X3_freematch_da" in all_final:
        pairs.append(("E7", "X3_freematch_da"))
        if "E8_fm" in all_final:
            pairs.append(("E8_fm", "X3_freematch_da"))
    if "X2_rad_dino" in all_final and "X1_rad_dino" in all_final:
        pairs.append(("X1_rad_dino", "X2_rad_dino"))
    if "X2_rad_dino_trim" in all_final and "X1_rad_dino_trim" in all_final:
        pairs.append(("X1_rad_dino_trim", "X2_rad_dino_trim"))

    pb_lines = [
        "# Paired Bootstrap Test Comparisons (`reports/tables_paired_bootstrap.md`)",
        "",
        "Computed on identical bootstrap resamples (`n_resamples=2000`, `seed=42`) over pooled 3-seed test predictions (and seed 42).",
        "",
        "| Comparison (B vs A) | Scope | Macro-F1 (A) | Macro-F1 (B) | Diff (B - A) | 95% Bootstrap CI | Two-Sided p |",
        "|---------------------|-------|-------------:|-------------:|-------------:|------------------|------------:|",
    ]
    for a_tag, b_tag in pairs:
        if a_tag not in all_final or b_tag not in all_final:
            continue
        runs_a = {int(r["seed"]): r for r in all_final[a_tag]}
        runs_b = {int(r["seed"]): r for r in all_final[b_tag]}
        common_seeds = sorted(set(runs_a) & set(runs_b))
        if not common_seeds:
            continue
        y_pool = np.concatenate([np.asarray(runs_a[s]["test_labels"], dtype=np.int64) for s in common_seeds])
        pa_pool = np.concatenate([np.asarray(runs_a[s]["test_preds"], dtype=np.int64) for s in common_seeds])
        pb_pool = np.concatenate([np.asarray(runs_b[s]["test_preds"], dtype=np.int64) for s in common_seeds])
        res_pool = paired_bootstrap_macro_f1(y_pool, pa_pool, pb_pool, n_classes=3, n_resamples=2000, seed=42)
        summary_json["paired_bootstrap"][f"{b_tag}_vs_{a_tag}"] = res_pool
        pb_lines.append(
            f"| `{b_tag}` vs `{a_tag}` | pooled ({len(common_seeds)} seeds) | {res_pool['macro_f1_a']:.4f} | "
            f"{res_pool['macro_f1_b']:.4f} | {res_pool['diff_b_minus_a']:+.4f} | "
            f"[{res_pool['ci_low']:+.4f}, {res_pool['ci_high']:+.4f}] | {res_pool['p_value_two_sided']:.4f} |"
        )
    (reports_dir / "tables_paired_bootstrap.md").write_text("\n".join(pb_lines) + "\n", encoding="utf-8")

    # 4. S1 Post-hoc De-duplicated Test Sensitivity Table
    tr_imgs, _, _ = load_split_tensors(REPO_ROOT / "data_medimeta", split="train")
    va_imgs, _, _ = load_split_tensors(REPO_ROOT / "data_medimeta", split="val")
    te_imgs, _, _ = load_split_tensors(REPO_ROOT / "data_medimeta", split="test")
    keep_mask = compute_dedup_test_keep_mask(
        tr_imgs.squeeze(1).numpy(), va_imgs.squeeze(1).numpy(), te_imgs.squeeze(1).numpy(), phash_threshold=2
    )
    dedup_lines = [
        "# S1 De-duplicated Test Sensitivity Check (`reports/tables_dedup_sensitivity.md`)",
        "",
        f"Post-hoc sensitivity on saved `--final` predictions removing test images matching train/val/prior-test by SHA-256 or `pHash <= 2` (`kept={int(keep_mask.sum())} / {len(keep_mask)}`, `removed={int((~keep_mask).sum())}`).",
        "",
        "| Exp | Domain | Official Test Macro-F1 (N=624) | Dedup Test Macro-F1 | Delta |",
        "|-----|--------|-------------------------------:|--------------------:|------:|",
    ]
    dedup_tags = ["E1", "E0", "E7", "A4_lora_raddino", "X1_rad_dino", "X1_rad_dino_trim", "X1_biomedclip", "X2_rad_dino", "X2_rad_dino_trim", "E8_fm", "X3_freematch_da"]
    if best_x1 and best_x1 not in dedup_tags:
        dedup_tags.append(best_x1)
    for tag in dedup_tags:
        if tag not in all_final:
            continue
        runs = all_final[tag]
        off_vals = [r["test_metrics"]["macro_f1"] for r in runs]
        ded_vals = [evaluate_posthoc_dedup(r, keep_mask)["metrics"]["macro_f1"] for r in runs]
        summary_json["dedup_sensitivity"][tag] = {
            "n_kept": int(keep_mask.sum()),
            "official_mean_std": _mean_std(off_vals),
            "dedup_mean_std": _mean_std(ded_vals),
        }
        dedup_lines.append(
            f"| `{tag}` | `{runs[0]['domain']}` | {_fmt_ms(off_vals)} | {_fmt_ms(ded_vals)} | "
            f"{np.mean(ded_vals) - np.mean(off_vals):+.4f} |"
        )
    (reports_dir / "tables_dedup_sensitivity.md").write_text("\n".join(dedup_lines) + "\n", encoding="utf-8")

    # 5. E10 Learning Curve Table
    e10_groups = [
        ("Baseline CNN", [("10%", "E10_base_10"), ("25%", "E1"), ("50%", "E10_base_50"), ("100%", "E0")]),
        ("Supervised E7", [("10%", "E10_e7_10"), ("25%", "E7"), ("50%", "E10_e7_50"), ("100%", "E10_e7_100")]),
    ]
    if best_x1:
        e10_groups.append(
            (f"Foundation Probe ({best_x1})", [("10%", "E10_x1_10"), ("25%", best_x1), ("50%", "E10_x1_50"), ("100%", "E10_x1_100")])
        )
    e10_lines = [
        "# E10 Learning Curve (`10% / 25% / 50% / 100%` Nested Subsets)",
        "",
        "| Model Family | Fraction | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc |",
        "|--------------|---------:|-------------:|--------------:|-------------:|",
    ]
    for fam, items in e10_groups:
        for frac_lbl, tag in items:
            if tag not in all_final:
                continue
            agg = _aggregate_final(all_final[tag])
            rl = agg["raw_lists"]
            summary_json["e10"][f"{fam}_{frac_lbl}"] = agg
            e10_lines.append(
                f"| {fam} | {frac_lbl} | {_fmt_ms(rl['val_macro_f1'])} | {_fmt_ms(rl['test_macro_f1'])} | {_fmt_ms(rl['test_balanced_accuracy'])} |"
            )
    (reports_dir / "tables_e10_learning_curve.md").write_text("\n".join(e10_lines) + "\n", encoding="utf-8")

    (REPO_ROOT / "results" / "summary_tables.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print("Generated all summary tables cleanly.")


if __name__ == "__main__":
    main()
