"""Supervised training, checkpoint/resume, loss functions, and strict --final test guard."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from p06.data import (
    PneumoniaTensorDataset,
    build_transforms,
    load_split_tensors,
    make_nested_stratified_subsets,
    make_stratified_sampler,
    preprocess_images,
)
from p06.metrics import (
    apply_temperature,
    bootstrap_macro_f1_ci,
    compute_metrics,
    fit_temperature,
    softmax_np,
)
from p06.models import build_model, count_parameters


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_runtime_metadata(repo_root: Path) -> Dict[str, Any]:
    git_commit = "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
    except Exception:
        pass

    gpu_name = "CPU"
    gpu_vram_gb = 0.0
    nvsmi_csv = ""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                nvsmi_csv = proc.stdout.strip()
        except Exception:
            pass

    return {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "nvidia_smi": nvsmi_csv,
    }


def config_hash(cfg: Dict[str, Any]) -> str:
    encoded = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


class FocalLoss(nn.Module):
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


class LogitAdjustedLoss(nn.Module):
    """Menon et al. (2021) logit-adjusted cross-entropy for class imbalance."""

    def __init__(self, priors: torch.Tensor, tau: float = 1.0) -> None:
        super().__init__()
        log_priors = torch.log(priors.clamp(min=1e-8))
        self.register_buffer("adjustment", tau * log_priors)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment, targets)


def build_criterion(
    loss_name: str,
    train_subset_labels: np.ndarray,
    num_classes: int,
    label_smoothing: float = 0.05,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    counts = np.bincount(train_subset_labels, minlength=num_classes).astype(np.float64)
    priors = torch.tensor(counts / counts.sum(), dtype=torch.float32, device=device)
    inv_weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    weights_t = torch.tensor(inv_weights, dtype=torch.float32, device=device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss()
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weights_t)
    if loss_name == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if loss_name == "weighted_ls":
        return nn.CrossEntropyLoss(weight=weights_t, label_smoothing=label_smoothing)
    if loss_name == "focal":
        return FocalLoss(weight=weights_t, gamma=2.0)
    if loss_name == "logit_adjusted":
        return LogitAdjustedLoss(priors=priors, tau=1.0)
    raise ValueError(f"Unknown loss_name: {loss_name!r}")


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    amp_enabled = use_amp and (device.type == "cuda")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def _build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    arch = cfg["arch"]
    wd = float(cfg.get("weight_decay", 1e-4))
    head_lr = float(cfg.get("lr", 1e-3))
    backbone_lr = float(cfg.get("backbone_lr", head_lr))

    if arch == "baseline_cnn":
        return torch.optim.AdamW(model.parameters(), lr=head_lr, weight_decay=wd)

    backbone_params = model.backbone_trainable_parameters()
    head_params = model.head_trainable_parameters()
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    if not param_groups:
        raise RuntimeError("No trainable parameters found in model.")
    return torch.optim.AdamW(param_groups, lr=head_lr, weight_decay=wd)


def run_supervised_experiment(
    exp_id: str,
    seed: int,
    cfg: Dict[str, Any],
    data_path: Path,
    repo_root: Path,
    resume: bool = False,
    final_eval: bool = False,
    force_retest: bool = False,
) -> Dict[str, Any]:
    """Train on labeled subset (val-only model selection), save checkpoints & result JSON."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    arch = cfg["arch"]
    in_channels = int(cfg.get("in_channels", 1 if arch == "baseline_cnn" else 3))
    norm_mode = str(cfg.get("norm_mode", "medimeta" if arch == "baseline_cnn" else "imagenet"))
    preprocess_mode = str(cfg.get("preprocess", "raw"))
    aug_policy = str(cfg.get("aug_policy", "none"))
    label_fraction = float(cfg.get("label_fraction", 0.25))
    loss_name = str(cfg.get("loss", "ce"))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    stratified_sampler = bool(cfg.get("stratified_sampler", False))
    epochs = int(cfg.get("epochs", 30))
    batch_size = int(cfg.get("batch_size", 64 if device.type == "cuda" else 32))
    patience = int(cfg.get("patience", 10))
    gradual_unfreeze_epoch = cfg.get("gradual_unfreeze_epoch", None)
    num_workers = int(cfg.get("num_workers", 2 if os.name != "nt" else 0))

    # Load splits into RAM (never touch test unless final_eval=True)
    train_imgs, train_labels, classes = load_split_tensors(data_path, split="train")
    val_imgs, val_labels, _ = load_split_tensors(data_path, split="val")

    if preprocess_mode != "raw":
        train_imgs = preprocess_images(train_imgs, mode=preprocess_mode)
        val_imgs = preprocess_images(val_imgs, mode=preprocess_mode)

    subsets = make_nested_stratified_subsets(train_labels, fractions=(label_fraction,), seed=seed)
    train_idx = subsets[label_fraction]
    sub_labels = train_labels[train_idx]

    train_tf = build_transforms(aug_policy=aug_policy, in_channels=in_channels, norm_mode=norm_mode)
    eval_tf = build_transforms(aug_policy="none", in_channels=in_channels, norm_mode=norm_mode)

    train_ds = PneumoniaTensorDataset(train_imgs, train_labels, transform=train_tf, indices=train_idx)
    val_ds = PneumoniaTensorDataset(val_imgs, val_labels, transform=eval_tf)

    if stratified_sampler:
        sampler = make_stratified_sampler(sub_labels)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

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

    total_params, trainable_params = count_parameters(model)
    criterion = build_criterion(
        loss_name=loss_name,
        train_subset_labels=sub_labels,
        num_classes=len(classes),
        label_smoothing=label_smoothing,
        device=device,
    )
    optimizer = _build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = cfg.get("result_tag", exp_id)
    ckpt_dir = repo_root / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / f"{tag}_seed{seed}_last.pt"
    best_ckpt = ckpt_dir / f"{tag}_seed{seed}_best.pt"

    results_dir = repo_root / "results" / str(cfg.get("domain", "domain_a"))
    results_dir.mkdir(parents=True, exist_ok=True)
    val_result_path = results_dir / f"{tag}_seed{seed}.json"

    start_epoch = 1
    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []

    if resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        if ckpt.get("backbone_unfrozen", False) and hasattr(model, "set_backbone_frozen"):
            model.set_backbone_frozen(False)
            optimizer = _build_optimizer(model, cfg)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt.get("history", []))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    epoch_times: List[float] = []
    backbone_unfrozen = bool(not cfg.get("freeze_backbone", False))

    for epoch in range(start_epoch, epochs + 1):
        if (
            gradual_unfreeze_epoch is not None
            and epoch == int(gradual_unfreeze_epoch)
            and hasattr(model, "set_backbone_frozen")
            and not backbone_unfrozen
        ):
            model.set_backbone_frozen(False)
            backbone_unfrozen = True
            optimizer = _build_optimizer(model, cfg)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - epoch + 1)
            )

        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)

        val_logits, val_y = predict_logits(model, val_loader, device=device, use_amp=use_amp)
        val_probs = softmax_np(val_logits)
        val_m = compute_metrics(val_y, val_probs, classes)
        ep_dur = time.perf_counter() - ep_t0
        epoch_times.append(ep_dur)

        ma_window = [h["val_macro_f1"] for h in history[-2:]] + [val_m["macro_f1"]]
        val_ma3 = float(np.mean(ma_window))

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_m["macro_f1"],
            "val_macro_f1_ma3": val_ma3,
            "val_balanced_accuracy": val_m["balanced_accuracy"],
            "val_accuracy": val_m["accuracy"],
            "val_ece": val_m["ece"],
            "val_nll": val_m["nll"],
            "epoch_sec": ep_dur,
        }
        history.append(row)

        if val_m["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_m["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "best_val_macro_f1": best_val_macro_f1,
                    "cfg": cfg,
                    "classes": classes,
                    "backbone_unfrozen": backbone_unfrozen,
                },
                best_ckpt,
            )
        else:
            epochs_no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_macro_f1": best_val_macro_f1,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "backbone_unfrozen": backbone_unfrozen,
            },
            last_ckpt,
        )

        if epochs_no_improve >= patience:
            break

    total_sec = time.perf_counter() - t_start
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Reload best checkpoint for clean validation metrics + logits
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    if best_state.get("backbone_unfrozen", False) and hasattr(model, "set_backbone_frozen"):
        model.set_backbone_frozen(False)
    model.load_state_dict(best_state["model_state"])

    best_val_logits, best_val_y = predict_logits(model, val_loader, device=device, use_amp=use_amp)
    best_val_probs = softmax_np(best_val_logits)
    best_val_metrics = compute_metrics(best_val_y, best_val_probs, classes)
    temperature = fit_temperature(best_val_logits, best_val_y)
    cal_val_probs = apply_temperature(best_val_logits, temperature)
    cal_val_metrics = compute_metrics(best_val_y, cal_val_probs, classes)

    # Train-subset metrics for sanity / overfit checks
    eval_train_ds = PneumoniaTensorDataset(train_imgs, train_labels, transform=eval_tf, indices=train_idx)
    eval_train_loader = DataLoader(eval_train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    tr_logits, tr_y = predict_logits(model, eval_train_loader, device=device, use_amp=use_amp)
    tr_metrics = compute_metrics(tr_y, softmax_np(tr_logits), classes)

    runtime_meta = get_runtime_metadata(repo_root)
    payload: Dict[str, Any] = {
        "exp_id": exp_id,
        "result_tag": tag,
        "domain": cfg.get("domain", "domain_a"),
        "uses_unlabeled_pool": False,
        "seed": seed,
        "label_fraction": label_fraction,
        "n_train_samples": int(len(train_idx)),
        "n_val_samples": int(len(val_y)),
        "classes": classes,
        "config": cfg,
        "config_hash": config_hash(cfg),
        "model_params": {"total": total_params, "trainable": trainable_params},
        "runtime": {
            **runtime_meta,
            "total_train_sec": round(total_sec, 3),
            "sec_per_epoch_mean": round(float(np.mean(epoch_times)), 3) if epoch_times else 0.0,
            "peak_gpu_mem_mb": peak_mem_mb,
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
        },
        "best_checkpoint": str(best_ckpt.relative_to(repo_root)),
        "train_metrics": tr_metrics,
        "val_metrics": best_val_metrics,
        "val_temperature": temperature,
        "val_metrics_calibrated": cal_val_metrics,
        "val_bootstrap_macro_f1": bootstrap_macro_f1_ci(
            best_val_y, np.argmax(best_val_probs, axis=1), n_classes=len(classes)
        ),
        "history": history,
        "val_logits": best_val_logits.tolist(),
        "val_labels": best_val_y.tolist(),
    }

    val_result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if final_eval:
        test_imgs, test_labels, _ = load_split_tensors(data_path, split="test")
        if preprocess_mode != "raw":
            test_imgs = preprocess_images(test_imgs, mode=preprocess_mode)
        test_ds = PneumoniaTensorDataset(test_imgs, test_labels, transform=eval_tf)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_logits, test_y = predict_logits(model, test_loader, device=device, use_amp=use_amp)
        save_final_test_evaluation(
            exp_id=exp_id,
            tag=tag,
            domain=str(cfg.get("domain", "domain_a")),
            uses_unlabeled_pool=False,
            seed=seed,
            cfg=cfg,
            classes=classes,
            val_logits=best_val_logits,
            val_labels=best_val_y,
            test_logits=test_logits,
            test_labels=test_y,
            repo_root=repo_root,
            runtime_meta=runtime_meta,
            force_retest=force_retest,
        )

    return payload


def save_final_test_evaluation(
    exp_id: str,
    tag: str,
    domain: str,
    uses_unlabeled_pool: bool,
    seed: int,
    cfg: Dict[str, Any],
    classes: List[str],
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    repo_root: Path,
    runtime_meta: Dict[str, Any],
    force_retest: bool = False,
    reason: str = "final evaluation",
) -> Dict[str, Any]:
    """Enforce single test-set access per (config, seed) and log to results/test_access.log."""
    final_dir = repo_root / "results" / "final" / domain
    final_dir.mkdir(parents=True, exist_ok=True)
    out_path = final_dir / f"{tag}_seed{seed}.json"
    log_path = repo_root / "results" / "test_access.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not force_retest:
        raise RuntimeError(
            f"Refusing duplicate test read for {out_path}. Pass --force-retest only with justification."
        )

    c_hash = config_hash(cfg)
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{ts}\tdomain={domain}\texp={tag}\tseed={seed}\tcfg_hash={c_hash}\t"
            f"git={runtime_meta.get('git_commit', 'unknown')}\tforce={force_retest}\treason={reason}\n"
        )

    val_probs = softmax_np(val_logits)
    temperature = fit_temperature(val_logits, val_labels)
    test_probs_raw = softmax_np(test_logits)
    test_probs_cal = apply_temperature(test_logits, temperature)
    test_preds = np.argmax(test_probs_raw, axis=1)

    test_metrics_raw = compute_metrics(test_labels, test_probs_raw, classes)
    test_metrics_cal = compute_metrics(test_labels, test_probs_cal, classes)
    boot_ci = bootstrap_macro_f1_ci(test_labels, test_preds, n_classes=len(classes))

    final_payload = {
        "exp_id": exp_id,
        "result_tag": tag,
        "domain": domain,
        "uses_unlabeled_pool": uses_unlabeled_pool,
        "seed": seed,
        "classes": classes,
        "config": cfg,
        "config_hash": c_hash,
        "runtime": runtime_meta,
        "n_test_samples": int(len(test_labels)),
        "val_metrics": compute_metrics(val_labels, val_probs, classes),
        "val_temperature": float(temperature),
        "test_metrics": test_metrics_raw,
        "test_metrics_calibrated": test_metrics_cal,
        "test_bootstrap_macro_f1": boot_ci,
        "test_logits": np.asarray(test_logits, dtype=np.float64).tolist(),
        "test_probs": test_probs_raw.tolist(),
        "test_probs_calibrated": test_probs_cal.tolist(),
        "test_preds": test_preds.tolist(),
        "test_labels": np.asarray(test_labels, dtype=np.int64).tolist(),
    }
    out_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    return final_payload
