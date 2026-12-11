"""Phase 3 orchestrator: Domain A (25% supervised) -> Domain B (75% unlabeled) -> Final --final test."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.data import SEEDS  # noqa: E402
from p06.features import run_linear_probe_experiment, run_x2_self_training_experiment  # noqa: E402
from scripts.colab_manager import (  # noqa: E402
    SESSION_NAME,
    bootstrap_remote,
    colab_cmd,
    colab_exec,
    download_embeddings_cache,
    ensure_session,
    run_remote_job,
    stop_session,
    sync_checkpoint_to_remote,
    win_to_wsl,
)

TUNING_LOG = REPO_ROOT / "results" / "tuning_log.md"
DATA_PATH = REPO_ROOT / "data_medimeta"


def _append_tuning(line: str) -> None:
    TUNING_LOG.parent.mkdir(parents=True, exist_ok=True)
    if not TUNING_LOG.exists():
        TUNING_LOG.write_text(
            "# Validation Tuning Log (`results/tuning_log.md`)\n\n"
            "| Group | Candidate | Seed | Val Macro-F1 | Val Bal-Acc | Val ECE | Selected? |\n"
            "|-------|-----------|-----:|-------------:|------------:|--------:|-----------|\n",
            encoding="utf-8",
        )
    with TUNING_LOG.open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def _load_cfg(rel: str) -> Dict[str, Any]:
    with (REPO_ROOT / rel).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_cfg(rel: str, data: Dict[str, Any]) -> None:
    p = REPO_ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _reuse_seed42_winner(winner_tag: str, target_tag: str, domain: str = "domain_a") -> None:
    src = REPO_ROOT / "results" / domain / f"{winner_tag}_seed42.json"
    dst = REPO_ROOT / "results" / domain / f"{target_tag}_seed42.json"
    if src.is_file() and not dst.is_file():
        data = json.loads(src.read_text(encoding="utf-8"))
        data["exp_id"] = target_tag
        data["result_tag"] = target_tag
        dst.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _remote_cached(
    exp_id: str,
    seed: int,
    cfg_rel: str,
    download_ckpt: bool = False,
) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_rel)
    domain = str(cfg.get("domain", "domain_a"))
    tag = str(cfg.get("result_tag", exp_id))
    local_json = REPO_ROOT / "results" / domain / f"{tag}_seed{seed}.json"
    if local_json.is_file():
        data = json.loads(local_json.read_text(encoding="utf-8"))
        ckpt_rel = str(data.get("best_checkpoint", ""))
        if not download_ckpt or (ckpt_rel and (REPO_ROOT / ckpt_rel).is_file()):
            print(f"[SKIP] Local result exists: {local_json.relative_to(REPO_ROOT)}", flush=True)
            return data
        print(f"[RERUN] Result exists but local checkpoint missing ({ckpt_rel}); re-running {tag} seed={seed}...", flush=True)
    return run_remote_job(
        exp_id=exp_id,
        seed=seed,
        config_rel=cfg_rel,
        domain=domain,
        result_tag=tag,
        download_ckpt=download_ckpt,
    )


def _local_probe_cached(exp_id: str, seed: int, cfg_rel: str, final: bool = False) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_rel)
    domain = str(cfg.get("domain", "domain_a"))
    tag = str(cfg.get("result_tag", exp_id))
    local_json = REPO_ROOT / "results" / domain / f"{tag}_seed{seed}.json"
    if local_json.is_file() and not final:
        return json.loads(local_json.read_text(encoding="utf-8"))
    mode = cfg.get("mode", "linear_probe")
    if mode == "linear_probe":
        return run_linear_probe_experiment(
            exp_id=exp_id, seed=seed, cfg=cfg, data_path=DATA_PATH, repo_root=REPO_ROOT, final_eval=final
        )
    if mode == "x2_self_train":
        return run_x2_self_training_experiment(
            exp_id=exp_id, seed=seed, cfg=cfg, data_path=DATA_PATH, repo_root=REPO_ROOT, final_eval=final
        )
    raise ValueError(f"Unsupported local mode: {mode}")


def _extract_embeddings_remote(include_test: bool = False) -> None:
    cache_dir = REPO_ROOT / "cache" / "embeddings"
    needed_splits = ["train", "val", "test"] if include_test else ["train", "val"]
    backbones = [
        ("rad_dino", "raw"),
        ("rad_dino", "letterbox_trim"),
        ("rad_dino", "intensity_norm"),
        ("dinov2_base", "raw"),
        ("biomedclip", "raw"),
        ("densenet121_in", "raw"),
    ]
    missing = [
        (b, p, s)
        for b, p in backbones
        for s in needed_splits
        if not (cache_dir / f"{b}__{p}__{s}.npz").is_file()
    ]
    if not missing:
        print("[SKIP] All required embedding .npz files already cached locally.")
        return

    py_cmd = (
        "import os, subprocess, sys\n"
        "os.chdir('/content/p06')\n"
        "cmd = [sys.executable, 'scripts/extract_all_embeddings.py'"
        + (", '--include-test'" if include_test else "")
        + "]\n"
        "p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)\n"
        "print(p.stdout)\n"
        "if p.returncode != 0:\n"
        "    raise RuntimeError(f'extract_all_embeddings exited with {p.returncode}')\n"
    )
    rc, out, err = colab_exec(py_cmd, exec_timeout=1800)
    if rc != 0:
        raise RuntimeError(f"Remote embedding extraction failed: {err or out}")
    download_embeddings_cache()


def run_stage_a_embeddings_and_x1() -> Tuple[str, str]:
    """Run all X1 foundation-model probes across 3 seeds and select top X1 config on val."""
    _extract_embeddings_remote(include_test=False)

    x1_configs = [
        ("X1_rad_dino", "configs/X1_rad_dino.yaml"),
        ("X1_rad_dino_trim", "configs/X1_rad_dino_trim.yaml"),
        ("X1_rad_dino_norm", "configs/X1_rad_dino_norm.yaml"),
        ("X1_dinov2", "configs/X1_dinov2.yaml"),
        ("X1_biomedclip", "configs/X1_biomedclip.yaml"),
        ("X1_densenet121", "configs/X1_densenet121.yaml"),
    ]

    mean_scores: Dict[str, float] = {}
    for tag, cfg_rel in x1_configs:
        vals = []
        for s in SEEDS:
            res = _local_probe_cached(tag, s, cfg_rel)
            vm = res["val_metrics"]
            vals.append(vm["macro_f1"])
            _append_tuning(
                f"| X1 | {tag} | {s} | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |"
            )
        mean_scores[tag] = sum(vals) / len(vals)

    best_x1_tag = max(mean_scores, key=lambda k: mean_scores[k])
    best_x1_cfg_rel = dict(x1_configs)[best_x1_tag]
    print(f"[X1 WINNER] {best_x1_tag} (mean val macro_f1={mean_scores[best_x1_tag]:.4f})")

    # E10 learning curve for best X1 (10%, 50%, 100%)
    best_cfg = _load_cfg(best_x1_cfg_rel)
    for frac, fname in [(0.10, "10"), (0.50, "50"), (1.00, "100")]:
        c_rel = f"configs/E10_x1_{fname}.yaml"
        c_data = {
            **best_cfg,
            "result_tag": f"E10_x1_{fname}",
            "label_fraction": frac,
        }
        _write_cfg(c_rel, c_data)
        for s in SEEDS:
            _local_probe_cached(f"E10_x1_{fname}", s, c_rel)

    return best_x1_tag, best_x1_cfg_rel


def run_stage_b1_baselines_and_ablations() -> Tuple[str, Dict[str, Any]]:
    """Stage B1: E0/E1/E2/E3/E4/E5/E6 + Phase 1 controlled ablations A1-A3; writes E7.yaml."""
    # Ensure E1 & E0 all 3 seeds have checkpoints
    for s in SEEDS:
        _remote_cached("E1", s, "configs/E1.yaml", download_ckpt=True)
        _remote_cached("E0", s, "configs/E0.yaml", download_ckpt=True)

    # E2: compare light vs strong on seed 42 val
    e2_cands = [("light", "configs/E2_light.yaml"), ("strong", "configs/E2_strong.yaml")]
    e2_scores = {}
    for name, c_rel in e2_cands:
        res = _remote_cached(f"E2_{name}", 42, c_rel, download_ckpt=False)
        vm = res["val_metrics"]
        e2_scores[name] = vm["macro_f1"]
        _append_tuning(f"| E2 | E2_{name} | 42 | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |")
    best_e2_name = max(e2_scores, key=lambda k: e2_scores[k])
    best_e2_cfg_rel = dict(e2_cands)[best_e2_name]
    _write_cfg("configs/E2.yaml", {**_load_cfg(best_e2_cfg_rel), "result_tag": "E2"})
    for s in SEEDS:
        _remote_cached("E2", s, "configs/E2.yaml", download_ckpt=True)

    # E3: compare loss functions on seed 42 val
    e3_cands = [
        ("wce", "configs/E3_wce.yaml"),
        ("ls", "configs/E3_ls.yaml"),
        ("wls", "configs/E3_wls.yaml"),
        ("logit_adj", "configs/E3_logit_adj.yaml"),
    ]
    e3_scores = {}
    for name, c_rel in e3_cands:
        res = _remote_cached(f"E3_{name}", 42, c_rel, download_ckpt=False)
        vm = res["val_metrics"]
        e3_scores[name] = vm["macro_f1"]
        _append_tuning(f"| E3 | E3_{name} | 42 | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |")
    best_e3_name = max(e3_scores, key=lambda k: e3_scores[k])
    best_e3_cfg = _load_cfg(dict(e3_cands)[best_e3_name])
    _write_cfg("configs/E3.yaml", {**best_e3_cfg, "result_tag": "E3"})
    for s in SEEDS:
        _remote_cached("E3", s, "configs/E3.yaml", download_ckpt=True)

    # E4: best E2 aug + best E3 loss
    best_e2_cfg = _load_cfg(best_e2_cfg_rel)
    e4_cfg = {
        **best_e3_cfg,
        "result_tag": "E4",
        "aug_policy": best_e2_cfg["aug_policy"],
    }
    _write_cfg("configs/E4.yaml", e4_cfg)
    for s in SEEDS:
        _remote_cached("E4", s, "configs/E4.yaml", download_ckpt=True)

    # E5: pretrained frozen backbones on seed 42 val
    e5_cands = [
        ("resnet18", "configs/E5_resnet18.yaml"),
        ("densenet121", "configs/E5_densenet121.yaml"),
        ("convnext", "configs/E5_convnext.yaml"),
    ]
    e5_scores = {}
    for name, c_rel in e5_cands:
        res = _remote_cached(f"E5_{name}", 42, c_rel, download_ckpt=False)
        vm = res["val_metrics"]
        e5_scores[name] = vm["macro_f1"]
        _append_tuning(f"| E5 | E5_{name} | 42 | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |")
    best_e5_name = max(e5_scores, key=lambda k: e5_scores[k])
    _write_cfg("configs/E5.yaml", {**_load_cfg(dict(e5_cands)[best_e5_name]), "result_tag": "E5"})
    for s in SEEDS:
        _remote_cached("E5", s, "configs/E5.yaml", download_ckpt=True)

    # E6: pretrained full fine-tuning (+ gradual unfreeze) on seed 42 val
    e6_cands = [
        ("resnet18", "configs/E6_resnet18.yaml"),
        ("densenet121", "configs/E6_densenet121.yaml"),
        ("convnext", "configs/E6_convnext.yaml"),
        ("gradual", "configs/E6_gradual.yaml"),
    ]
    e6_scores = {}
    for name, c_rel in e6_cands:
        res = _remote_cached(f"E6_{name}", 42, c_rel, download_ckpt=False)
        vm = res["val_metrics"]
        e6_scores[name] = vm["macro_f1"]
        _append_tuning(f"| E6 | E6_{name} | 42 | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |")
    best_e6_name = max(e6_scores, key=lambda k: e6_scores[k])
    best_e6_cfg = _load_cfg(dict(e6_cands)[best_e6_name])
    _write_cfg("configs/E6.yaml", {**best_e6_cfg, "result_tag": "E6"})
    for s in SEEDS:
        _remote_cached("E6", s, "configs/E6.yaml", download_ckpt=True)

    # Phase 1 controlled ablations A1/A2/A3 around best E6 architecture (seed 42 val)
    base_e6_score = e6_scores[best_e6_name]
    ab_cfgs = {
        "A1_trim": {**best_e6_cfg, "result_tag": "A1_trim", "preprocess": "letterbox_trim"},
        "A2_norm": {**best_e6_cfg, "result_tag": "A2_norm", "preprocess": "intensity_norm"},
        "A3_stratified": {**best_e6_cfg, "result_tag": "A3_stratified", "stratified_sampler": True},
    }
    ab_scores = {}
    for ab_tag, ab_data in ab_cfgs.items():
        c_rel = f"configs/{ab_tag}.yaml"
        _write_cfg(c_rel, ab_data)
        res = _remote_cached(ab_tag, 42, c_rel, download_ckpt=False)
        vm = res["val_metrics"]
        ab_scores[ab_tag] = vm["macro_f1"]
        _append_tuning(f"| Phase1-Abl | {ab_tag} | 42 | {vm['macro_f1']:.4f} | {vm['balanced_accuracy']:.4f} | {vm['ece']:.4f} | cand |")

    chosen_pre = "raw"
    if ab_scores["A1_trim"] > base_e6_score and ab_scores["A1_trim"] >= ab_scores["A2_norm"]:
        chosen_pre = "letterbox_trim"
    elif ab_scores["A2_norm"] > base_e6_score:
        chosen_pre = "intensity_norm"

    e7_cfg = {
        **best_e6_cfg,
        "result_tag": "E7",
        "preprocess": chosen_pre,
        "aug_policy": best_e2_cfg["aug_policy"],
        "loss": best_e3_cfg["loss"],
        "label_smoothing": best_e3_cfg.get("label_smoothing", 0.05),
        "epochs": 35,
        "patience": 10,
    }
    _write_cfg("configs/E7.yaml", e7_cfg)
    print(f"[STAGE B1 DONE] Best E6={best_e6_name}, pre={chosen_pre}, aug={e7_cfg['aug_policy']}, loss={e7_cfg['loss']}", flush=True)
    return chosen_pre, e7_cfg


def run_stage_b2_e7_lora_and_e10(chosen_pre: str, e7_cfg: Dict[str, Any]) -> None:
    """Stage B2: E7 (3 seeds), A4 LoRA RAD-DINO (3 seeds), and E10 CNN learning curves."""
    for s in SEEDS:
        _remote_cached("E7", s, "configs/E7.yaml", download_ckpt=True)

    a4_cfg = {
        **_load_cfg("configs/A4_lora_raddino.yaml"),
        "preprocess": chosen_pre,
        "loss": e7_cfg["loss"],
        "label_smoothing": e7_cfg.get("label_smoothing", 0.05),
    }
    _write_cfg("configs/A4_lora_raddino.yaml", a4_cfg)
    for s in SEEDS:
        _remote_cached("A4_lora_raddino", s, "configs/A4_lora_raddino.yaml", download_ckpt=False)

    e1_cfg = _load_cfg("configs/E1.yaml")
    for frac, fname in [(0.10, "10"), (0.50, "50")]:
        c_rel = f"configs/E10_base_{fname}.yaml"
        _write_cfg(c_rel, {**e1_cfg, "result_tag": f"E10_base_{fname}", "label_fraction": frac})
        for s in SEEDS:
            _remote_cached(f"E10_base_{fname}", s, c_rel, download_ckpt=True)

    for frac, fname in [(0.10, "10"), (0.50, "50"), (1.00, "100")]:
        c_rel = f"configs/E10_e7_{fname}.yaml"
        _write_cfg(c_rel, {**e7_cfg, "result_tag": f"E10_e7_{fname}", "label_fraction": frac})
        for s in SEEDS:
            _remote_cached(f"E10_e7_{fname}", s, c_rel, download_ckpt=True)


def run_stage_c_domain_b(e7_cfg: Dict[str, Any]) -> None:
    """Domain B (Separate 75% Unlabeled Pool): X2, E8_pl, E8_fm, X3_freematch_da across 3 seeds."""
    # X2 on frozen foundation embeddings (rad_dino raw/trim + biomedclip)
    for tag, c_rel in [
        ("X2_rad_dino", "configs/X2_rad_dino.yaml"),
        ("X2_rad_dino_trim", "configs/X2_rad_dino_trim.yaml"),
        ("X2_biomedclip", "configs/X2_biomedclip.yaml"),
    ]:
        for s in SEEDS:
            _local_probe_cached(tag, s, c_rel)

    # Align E8_pl, E8_fm, X3_freematch_da with E7's winning arch/preprocess/loss for fair comparison
    for ssl_tag in ("E8_pl", "E8_fm", "X3_freematch_da"):
        c_rel = f"configs/{ssl_tag}.yaml"
        c_data = _load_cfg(c_rel)
        c_data["arch"] = e7_cfg["arch"]
        c_data["preprocess"] = e7_cfg["preprocess"]
        c_data["loss"] = e7_cfg["loss"]
        c_data["label_smoothing"] = e7_cfg.get("label_smoothing", 0.05)
        c_data["init_checkpoint"] = "checkpoints/E7/E7_seed{seed}_best.pt"
        _write_cfg(c_rel, c_data)

    # Re-upload updated code/configs and sync E7 checkpoints on demand
    bootstrap_remote(upload_data=False, upload_code=True)
    for s in SEEDS:
        sync_checkpoint_to_remote(f"checkpoints/E7/E7_seed{s}_best.pt")

    for ssl_tag in ("E8_pl", "E8_fm", "X3_freematch_da"):
        c_rel = f"configs/{ssl_tag}.yaml"
        for s in SEEDS:
            _remote_cached(ssl_tag, s, c_rel, download_ckpt=True)


def run_stage_d_final_test(best_x1_tag: str) -> None:
    """One-time --final test evaluation for all chosen Domain A and Domain B configurations."""
    # Extract test embeddings on Colab once
    _extract_embeddings_remote(include_test=True)

    # Local final test eval for X1 and X2 embedding models
    local_final_tags = [
        ("X1_rad_dino", "configs/X1_rad_dino.yaml"),
        ("X1_rad_dino_trim", "configs/X1_rad_dino_trim.yaml"),
        ("X1_rad_dino_norm", "configs/X1_rad_dino_norm.yaml"),
        ("X1_dinov2", "configs/X1_dinov2.yaml"),
        ("X1_biomedclip", "configs/X1_biomedclip.yaml"),
        ("X1_densenet121", "configs/X1_densenet121.yaml"),
        ("E10_x1_10", "configs/E10_x1_10.yaml"),
        ("E10_x1_50", "configs/E10_x1_50.yaml"),
        ("E10_x1_100", "configs/E10_x1_100.yaml"),
        ("X2_rad_dino", "configs/X2_rad_dino.yaml"),
        ("X2_rad_dino_trim", "configs/X2_rad_dino_trim.yaml"),
        ("X2_biomedclip", "configs/X2_biomedclip.yaml"),
    ]
    for tag, c_rel in local_final_tags:
        cfg = _load_cfg(c_rel)
        dom = str(cfg.get("domain", "domain_a"))
        for s in SEEDS:
            f_out = REPO_ROOT / "results" / "final" / dom / f"{tag}_seed{s}.json"
            if not f_out.is_file():
                _local_probe_cached(tag, s, c_rel, final=True)

    # Neural checkpoints evaluated on Colab GPU via scripts/eval_final_checkpoints.py
    neural_tags = [
        "E0",
        "E1",
        "E2",
        "E3",
        "E4",
        "E5",
        "E6",
        "E7",
        "A4_lora_raddino",
        "E10_base_10",
        "E10_base_50",
        "E10_e7_10",
        "E10_e7_50",
        "E10_e7_100",
        "E8_pl",
        "E8_fm",
        "X3_freematch_da",
    ]
    # Re-upload latest scripts/eval_final_checkpoints.py & val JSONs, plus sync missing checkpoints
    bootstrap_remote(upload_data=False, upload_code=True)
    for tag in neural_tags:
        for s in SEEDS:
            for dom in ("domain_a", "domain_b"):
                jp = REPO_ROOT / "results" / dom / f"{tag}_seed{s}.json"
                if jp.is_file():
                    d = json.loads(jp.read_text(encoding="utf-8"))
                    ckpt_rel = str(d.get("best_checkpoint", ""))
                    if ckpt_rel:
                        sync_checkpoint_to_remote(ckpt_rel)
    py_cmd = (
        "import os, subprocess, sys\n"
        "os.chdir('/content/p06')\n"
        f"cmd = [sys.executable, 'scripts/eval_final_checkpoints.py', '--tags'] + {neural_tags!r}\n"
        "p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)\n"
        "print(p.stdout)\n"
        "if p.returncode != 0:\n"
        "    raise RuntimeError(f'eval_final_checkpoints exited with {p.returncode}')\n"
    )
    rc, out, err = colab_exec(py_cmd, exec_timeout=1800)
    if rc != 0:
        raise RuntimeError(f"Final neural test eval failed: {err or out}")

    # Download all results/final/** and results/test_access.log
    rc_ls, out_ls, _ = colab_exec(
        "import glob\nprint('\\n'.join(sorted(glob.glob('/content/p06/results/final/**/*.json', recursive=True))))\n",
        exec_timeout=60,
    )
    for line in out_ls.splitlines():
        line = line.strip()
        if line.endswith(".json"):
            rel = line.replace("/content/p06/", "")
            local_p = REPO_ROOT / rel
            local_p.parent.mkdir(parents=True, exist_ok=True)
            if not local_p.is_file():
                colab_cmd(f'colab download -s {SESSION_NAME} "{line}" "{win_to_wsl(local_p)}"', timeout=120)

    local_tlog = REPO_ROOT / "results" / "test_access.log"
    remote_tlog = REPO_ROOT / "results" / "test_access_remote.log"
    rc_tl, _, _ = colab_cmd(
        f'colab download -s {SESSION_NAME} "/content/p06/results/test_access.log" "{win_to_wsl(remote_tlog)}"',
        timeout=60,
    )
    if rc_tl == 0 and remote_tlog.is_file():
        existing_lines = local_tlog.read_text(encoding="utf-8").splitlines() if local_tlog.is_file() else []
        remote_lines = remote_tlog.read_text(encoding="utf-8").splitlines()
        seen = set(existing_lines)
        merged = list(existing_lines) + [ln for ln in remote_lines if ln.strip() and ln not in seen]
        local_tlog.write_text("\n".join(merged) + "\n", encoding="utf-8")
        remote_tlog.unlink(missing_ok=True)


def _detect_best_x1_tag() -> str:
    scores: Dict[str, List[float]] = {}
    for p in (REPO_ROOT / "results" / "domain_a").glob("X1_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        scores.setdefault(str(d["result_tag"]), []).append(float(d["val_metrics"]["macro_f1"]))
    if not scores:
        return "X1_rad_dino"
    return max(scores, key=lambda k: sum(scores[k]) / len(scores[k]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "a", "b1", "b2", "b", "c", "final"], default="all")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    ensure_session()
    try:
        bootstrap_remote(upload_data=True, upload_code=True)
        best_x1_tag = _detect_best_x1_tag()
        e7_cfg = _load_cfg("configs/E7.yaml") if (REPO_ROOT / "configs" / "E7.yaml").is_file() else _load_cfg("configs/E6_densenet121.yaml")
        chosen_pre = str(e7_cfg.get("preprocess", "raw"))

        if args.stage in ("all", "a"):
            best_x1_tag, _ = run_stage_a_embeddings_and_x1()
        if args.stage in ("all", "b", "b1"):
            chosen_pre, e7_cfg = run_stage_b1_baselines_and_ablations()
        if args.stage in ("all", "b", "b2"):
            run_stage_b2_e7_lora_and_e10(chosen_pre, e7_cfg)
        if args.stage in ("all", "c"):
            run_stage_c_domain_b(e7_cfg)
        if args.stage in ("all", "final"):
            run_stage_d_final_test(best_x1_tag)
        if not args.keep:
            stop_session()
    except Exception:
        if args.keep:
            print("[colab_manager] Leaving session alive due to --keep.", flush=True)
        raise


if __name__ == "__main__":
    main()
