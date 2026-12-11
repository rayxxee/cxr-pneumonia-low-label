"""Domain B (Separate 75% Unlabeled Pool): Pseudo-labeling, FixMatch, and FreeMatch+DA."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from p06.data import (
    PneumoniaTensorDataset,
    WeakStrongUnlabeledDataset,
    build_transforms,
    get_labeled_unlabeled_split,
    load_split_tensors,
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
from p06.train import (
    build_criterion,
    config_hash,
    get_runtime_metadata,
    predict_logits,
    save_final_test_evaluation,
    set_global_seed,
)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


@torch.no_grad()
def _collect_ssl_diagnostics(
    eval_model: nn.Module,
    unlabeled_loader_weak: DataLoader,
    y_u_hidden_diag_only: np.ndarray,
    classes: List[str],
    device: torch.device,
    use_amp: bool,
    tau_per_class: np.ndarray,
    p_model_ema: Optional[np.ndarray] = None,
    p_target: Optional[np.ndarray] = None,
    use_da: bool = False,
) -> Dict[str, Any]:
    """Read-only hidden-label diagnostic pass for reporting SSL pseudo-label quality."""
    logits, _ = predict_logits(eval_model, unlabeled_loader_weak, device=device, use_amp=use_amp)
    probs = softmax_np(logits)
    if use_da and p_model_ema is not None and p_target is not None:
        scaled = probs * (p_target / np.clip(p_model_ema, 1e-6, 1.0))
        probs = scaled / np.sum(scaled, axis=1, keepdims=True)

    preds = np.argmax(probs, axis=1)
    max_p = np.max(probs, axis=1)
    thresh_for_pred = tau_per_class[preds]
    mask = max_p >= thresh_for_pred

    n_u = len(y_u_hidden_diag_only)
    n_sel = int(np.sum(mask))
    b_idx = classes.index("BACTERIA") if "BACTERIA" in classes else 1
    v_idx = classes.index("VIRUS") if "VIRUS" in classes else 2

    if n_sel > 0:
        yt = y_u_hidden_diag_only[mask]
        yp = preds[mask]
        pseudo_acc = float(np.mean(yt == yp))
        b_as_v = int(np.sum((yt == b_idx) & (yp == v_idx)))
        v_as_b = int(np.sum((yt == v_idx) & (yp == b_idx)))
        hist = {classes[c]: int(np.sum(yp == c)) for c in range(len(classes))}
    else:
        pseudo_acc = None
        b_as_v = 0
        v_as_b = 0
        hist = {classes[c]: 0 for c in range(len(classes))}

    return {
        "n_selected": n_sel,
        "mask_rate": float(n_sel / max(1, n_u)),
        "pseudo_acc": pseudo_acc,
        "pred_class_hist": hist,
        "bacteria_as_virus": b_as_v,
        "virus_as_bacteria": v_as_b,
        "tau_per_class": [round(float(t), 4) for t in tau_per_class],
    }


def compute_ssl_batch_loss(
    logits_w: torch.Tensor,
    logits_s: torch.Tensor,
    ssl_mode: str,
    tau_fixed: float,
    ema_tau_g: torch.Tensor,
    ema_p_tilde: torch.Tensor,
    ema_p_model: torch.Tensor,
    p_target: torch.Tensor,
    fairness_weight: float = 0.01,
    ema_momentum: float = 0.999,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pure unlabeled SSL loss computation (accepts zero labels). Returns loss & updated EMA stats."""
    probs_w = torch.softmax(logits_w.detach(), dim=1)
    k = probs_w.shape[1]

    if ssl_mode == "fixmatch":
        max_probs, pseudo_targets = torch.max(probs_w, dim=1)
        mask = (max_probs >= tau_fixed).float()
        ce_u = F.cross_entropy(logits_s, pseudo_targets, reduction="none")
        loss_u = (ce_u * mask).mean()
        return loss_u, ema_tau_g, ema_p_tilde, ema_p_model, float(mask.mean().item())

    if ssl_mode == "freematch_da":
        # Distribution alignment (ReMixMatch)
        batch_p = probs_w.mean(dim=0)
        new_p_model = ema_momentum * ema_p_model + (1.0 - ema_momentum) * batch_p
        da_probs = probs_w * (p_target / new_p_model.clamp(min=1e-6))
        da_probs = da_probs / da_probs.sum(dim=1, keepdim=True).clamp(min=1e-6)

        max_probs, pseudo_targets = torch.max(da_probs, dim=1)
        # Self-adaptive global & local thresholds (FreeMatch)
        new_tau_g = ema_momentum * ema_tau_g + (1.0 - ema_momentum) * max_probs.mean()
        new_p_tilde = ema_momentum * ema_p_tilde + (1.0 - ema_momentum) * da_probs.mean(dim=0)
        tau_c = new_tau_g * (new_p_tilde / new_p_tilde.max().clamp(min=1e-6))
        mask = (max_probs >= tau_c[pseudo_targets]).float()

        ce_u = F.cross_entropy(logits_s, pseudo_targets, reduction="none")
        loss_u = (ce_u * mask).mean()

        # Class-fairness regularization encouraging predicted marginal alignment on strong views
        probs_s = torch.softmax(logits_s, dim=1)
        pred_marginal_s = probs_s.mean(dim=0).clamp(min=1e-6)
        hist_u = torch.bincount(pseudo_targets, minlength=k).float()
        # Match normalized pseudo-label histogram / target prior gently
        fair_target = p_target
        loss_fair = torch.sum(fair_target * torch.log((fair_target / pred_marginal_s).clamp(min=1e-6)))
        total_u = loss_u + fairness_weight * loss_fair
        return total_u, new_tau_g, new_p_tilde, new_p_model, float(mask.mean().item())

    raise ValueError(f"Unsupported ssl_mode for compute_ssl_batch_loss: {ssl_mode!r}")


def run_semisup_experiment(
    exp_id: str,
    seed: int,
    cfg: Dict[str, Any],
    data_path: Path,
    repo_root: Path,
    resume: bool = False,
    final_eval: bool = False,
    force_retest: bool = False,
) -> Dict[str, Any]:
    """Domain B: Run semi-supervised image-space training (`pseudo_label`, `fixmatch`, `freematch_da`)."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    arch = str(cfg["arch"])
    ssl_mode = str(cfg["ssl_mode"])
    in_channels = int(cfg.get("in_channels", 3))
    norm_mode = str(cfg.get("norm_mode", "imagenet"))
    preprocess_mode = str(cfg.get("preprocess", "raw"))
    label_fraction = float(cfg.get("label_fraction", 0.25))
    loss_name = str(cfg.get("loss", "weighted_ls"))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    batch_size = int(cfg.get("batch_size", 32))
    mu = int(cfg.get("mu", 2))
    epochs = int(cfg.get("epochs", 25))
    patience = int(cfg.get("patience", 8))
    lambda_u = float(cfg.get("lambda_u", 1.0))
    tau_fixed = float(cfg.get("tau", 0.95))
    lr = float(cfg.get("lr", 1e-4))
    backbone_lr = float(cfg.get("backbone_lr", 3e-5))
    ema_decay = float(cfg.get("ema_decay", 0.999))
    num_workers = int(cfg.get("num_workers", 2 if os.name != "nt" else 0))

    train_imgs, train_labels, classes = load_split_tensors(data_path, split="train")
    val_imgs, val_labels, _ = load_split_tensors(data_path, split="val")
    if preprocess_mode != "raw":
        train_imgs = preprocess_images(train_imgs, mode=preprocess_mode)
        val_imgs = preprocess_images(val_imgs, mode=preprocess_mode)

    labeled_idx, unlabeled_idx = get_labeled_unlabeled_split(
        train_labels, fraction=label_fraction, seed=seed
    )
    y_labeled = train_labels[labeled_idx]
    # Hidden labels ONLY for diagnostic callback reporting
    y_u_hidden_diag_only = train_labels[unlabeled_idx]

    weak_tf = build_transforms(aug_policy="light", in_channels=in_channels, norm_mode=norm_mode)
    strong_tf = build_transforms(aug_policy="strong", in_channels=in_channels, norm_mode=norm_mode)
    eval_tf = build_transforms(aug_policy="none", in_channels=in_channels, norm_mode=norm_mode)

    labeled_ds = PneumoniaTensorDataset(train_imgs, train_labels, transform=weak_tf, indices=labeled_idx)
    unlabeled_ws_ds = WeakStrongUnlabeledDataset(
        train_imgs, unlabeled_idx, weak_transform=weak_tf, strong_transform=strong_tf
    )
    # Read-only weak view loader for diagnostics (no labels inside dataset!)
    unlabeled_eval_ds = PneumoniaTensorDataset(
        train_imgs, np.zeros(len(train_imgs), dtype=np.int64), transform=eval_tf, indices=unlabeled_idx
    )
    val_ds = PneumoniaTensorDataset(val_imgs, val_labels, transform=eval_tf)

    labeled_loader = DataLoader(
        labeled_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    unlabeled_loader = DataLoader(
        unlabeled_ws_ds,
        batch_size=batch_size * mu,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    unlabeled_diag_loader = DataLoader(
        unlabeled_eval_ds, batch_size=64, shuffle=False, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    model = build_model(
        arch=arch,
        num_classes=len(classes),
        in_channels=in_channels,
        freeze_backbone=False,
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)

    init_ckpt_tmpl = cfg.get("init_checkpoint", "checkpoints/E7/E7_seed{seed}_best.pt")
    init_ckpt_path = repo_root / str(init_ckpt_tmpl).format(seed=seed)
    if init_ckpt_path.is_file():
        init_state = torch.load(init_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(init_state["model_state"])

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad = False

    criterion_sup = build_criterion(
        loss_name=loss_name,
        train_subset_labels=y_labeled,
        num_classes=len(classes),
        label_smoothing=label_smoothing,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_trainable_parameters(), "lr": backbone_lr},
            {"params": model.head_trainable_parameters(), "lr": lr},
        ],
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = cfg.get("result_tag", exp_id)
    ckpt_dir = repo_root / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / f"{tag}_seed{seed}_last.pt"
    best_ckpt = ckpt_dir / f"{tag}_seed{seed}_best.pt"

    results_dir = repo_root / "results" / "domain_b"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{tag}_seed{seed}.json"

    k = len(classes)
    counts = np.bincount(y_labeled, minlength=k).astype(np.float64)
    p_target = torch.tensor(counts / counts.sum(), dtype=torch.float32, device=device)
    ema_tau_g = torch.tensor(1.0 / k, dtype=torch.float32, device=device)
    ema_p_tilde = torch.full((k,), 1.0 / k, dtype=torch.float32, device=device)
    ema_p_model = torch.full((k,), 1.0 / k, dtype=torch.float32, device=device)

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 1
    history: List[Dict[str, Any]] = []
    ssl_diag_history: List[Dict[str, Any]] = []

    if resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt.get("history", []))
        ssl_diag_history = list(ckpt.get("ssl_diag_history", []))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    epoch_times: List[float] = []

    if ssl_mode == "pseudo_label":
        n_rounds = int(cfg.get("n_rounds", 3))
        epochs_per_round = int(cfg.get("epochs_per_round", 8))
        pl_tau = float(cfg.get("tau", 0.90))

        for rnd in range(1, n_rounds + 1):
            u_logits, _ = predict_logits(ema_model, unlabeled_diag_loader, device=device, use_amp=use_amp)
            u_probs = softmax_np(u_logits)
            u_preds = np.argmax(u_probs, axis=1)
            u_conf = np.max(u_probs, axis=1)
            sel_mask = u_conf >= pl_tau

            diag = _collect_ssl_diagnostics(
                ema_model,
                unlabeled_diag_loader,
                y_u_hidden_diag_only,
                classes,
                device,
                use_amp,
                tau_per_class=np.full(k, pl_tau),
            )
            diag["round"] = rnd
            ssl_diag_history.append(diag)

            sel_indices = unlabeled_idx[sel_mask]
            sel_pseudo_y = u_preds[sel_mask]
            comb_imgs = torch.cat([train_imgs[labeled_idx], train_imgs[sel_indices]], dim=0)
            comb_y = np.concatenate([y_labeled, sel_pseudo_y])
            comb_ds = PneumoniaTensorDataset(comb_imgs, comb_y, transform=weak_tf)
            comb_loader = DataLoader(comb_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)

            for sub_ep in range(1, epochs_per_round + 1):
                ep_idx = (rnd - 1) * epochs_per_round + sub_ep
                ep_t0 = time.perf_counter()
                model.train()
                run_loss = 0.0
                n_seen = 0
                for x, y in comb_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss = criterion_sup(model(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    _update_ema(ema_model, model, decay=ema_decay)
                    run_loss += float(loss.item()) * len(y)
                    n_seen += len(y)

                val_logits, val_y = predict_logits(ema_model, val_loader, device=device, use_amp=use_amp)
                val_m = compute_metrics(val_y, softmax_np(val_logits), classes)
                ep_dur = time.perf_counter() - ep_t0
                epoch_times.append(ep_dur)
                history.append(
                    {
                        "epoch": ep_idx,
                        "round": rnd,
                        "train_loss": run_loss / max(1, n_seen),
                        "val_macro_f1": val_m["macro_f1"],
                        "val_balanced_accuracy": val_m["balanced_accuracy"],
                        "epoch_sec": ep_dur,
                    }
                )
                if val_m["macro_f1"] > best_val_macro_f1:
                    best_val_macro_f1 = val_m["macro_f1"]
                    best_epoch = ep_idx
                    torch.save(
                        {"epoch": ep_idx, "model_state": ema_model.state_dict(), "best_val_macro_f1": best_val_macro_f1},
                        best_ckpt,
                    )
    else:
        for epoch in range(start_epoch, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            sup_iter = iter(labeled_loader)
            run_loss_sup = 0.0
            run_loss_u = 0.0
            n_steps = 0

            for x_uw, x_us in unlabeled_loader:
                try:
                    x_l, y_l = next(sup_iter)
                except StopIteration:
                    sup_iter = iter(labeled_loader)
                    x_l, y_l = next(sup_iter)

                x_l = x_l.to(device, non_blocking=True)
                y_l = y_l.to(device, non_blocking=True)
                x_uw = x_uw.to(device, non_blocking=True)
                x_us = x_us.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits_l = model(x_l)
                    loss_sup = criterion_sup(logits_l, y_l)
                    with torch.no_grad():
                        logits_uw = ema_model(x_uw) if ssl_mode == "freematch_da" else model(x_uw)
                    logits_us = model(x_us)
                    loss_u, ema_tau_g, ema_p_tilde, ema_p_model, _ = compute_ssl_batch_loss(
                        logits_w=logits_uw,
                        logits_s=logits_us,
                        ssl_mode=ssl_mode,
                        tau_fixed=tau_fixed,
                        ema_tau_g=ema_tau_g,
                        ema_p_tilde=ema_p_tilde,
                        ema_p_model=ema_p_model,
                        p_target=p_target,
                        fairness_weight=float(cfg.get("fairness_weight", 0.01)),
                    )
                    loss = loss_sup + lambda_u * loss_u

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                _update_ema(ema_model, model, decay=ema_decay)

                run_loss_sup += float(loss_sup.item())
                run_loss_u += float(loss_u.item())
                n_steps += 1

            scheduler.step()
            val_logits, val_y = predict_logits(ema_model, val_loader, device=device, use_amp=use_amp)
            val_m = compute_metrics(val_y, softmax_np(val_logits), classes)
            ep_dur = time.perf_counter() - ep_t0
            epoch_times.append(ep_dur)

            if ssl_mode == "freematch_da":
                tau_c_np = (
                    ema_tau_g * (ema_p_tilde / ema_p_tilde.max().clamp(min=1e-6))
                ).detach().cpu().numpy()
                diag = _collect_ssl_diagnostics(
                    ema_model,
                    unlabeled_diag_loader,
                    y_u_hidden_diag_only,
                    classes,
                    device,
                    use_amp,
                    tau_per_class=tau_c_np,
                    p_model_ema=ema_p_model.detach().cpu().numpy(),
                    p_target=p_target.detach().cpu().numpy(),
                    use_da=True,
                )
            else:
                diag = _collect_ssl_diagnostics(
                    ema_model,
                    unlabeled_diag_loader,
                    y_u_hidden_diag_only,
                    classes,
                    device,
                    use_amp,
                    tau_per_class=np.full(k, tau_fixed),
                )
            diag["epoch"] = epoch
            ssl_diag_history.append(diag)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss_sup": run_loss_sup / max(1, n_steps),
                    "train_loss_u": run_loss_u / max(1, n_steps),
                    "val_macro_f1": val_m["macro_f1"],
                    "val_balanced_accuracy": val_m["balanced_accuracy"],
                    "val_ece": val_m["ece"],
                    "epoch_sec": ep_dur,
                }
            )

            if val_m["macro_f1"] > best_val_macro_f1:
                best_val_macro_f1 = val_m["macro_f1"]
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {"epoch": epoch, "model_state": ema_model.state_dict(), "best_val_macro_f1": best_val_macro_f1},
                    best_ckpt,
                )
            else:
                epochs_no_improve += 1

            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "ema_state": ema_model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "history": history,
                    "ssl_diag_history": ssl_diag_history,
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

    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        ema_model.load_state_dict(best_state["model_state"])

    best_val_logits, best_val_y = predict_logits(ema_model, val_loader, device=device, use_amp=use_amp)
    best_val_probs = softmax_np(best_val_logits)
    val_metrics = compute_metrics(best_val_y, best_val_probs, classes)
    temperature = fit_temperature(best_val_logits, best_val_y)
    val_metrics_cal = compute_metrics(best_val_y, apply_temperature(best_val_logits, temperature), classes)

    runtime_meta = get_runtime_metadata(repo_root)
    total_params, trainable_params = count_parameters(model)

    payload: Dict[str, Any] = {
        "exp_id": exp_id,
        "result_tag": tag,
        "domain": "domain_b",
        "uses_unlabeled_pool": True,
        "ssl_mode": ssl_mode,
        "seed": seed,
        "label_fraction": label_fraction,
        "n_labeled_samples": int(len(labeled_idx)),
        "n_unlabeled_samples": int(len(unlabeled_idx)),
        "n_val_samples": int(len(best_val_y)),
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
        "best_checkpoint": str(best_ckpt.relative_to(repo_root)) if best_ckpt.is_file() else None,
        "val_metrics": val_metrics,
        "val_temperature": temperature,
        "val_metrics_calibrated": val_metrics_cal,
        "val_bootstrap_macro_f1": bootstrap_macro_f1_ci(
            best_val_y, np.argmax(best_val_probs, axis=1), n_classes=len(classes)
        ),
        "history": history,
        "pseudo_label_diagnostics_hidden_eval_only": ssl_diag_history,
        "val_logits": best_val_logits.tolist(),
        "val_labels": best_val_y.tolist(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if final_eval:
        test_imgs, test_labels, _ = load_split_tensors(data_path, split="test")
        if preprocess_mode != "raw":
            test_imgs = preprocess_images(test_imgs, mode=preprocess_mode)
        test_ds = PneumoniaTensorDataset(test_imgs, test_labels, transform=eval_tf)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=num_workers)
        test_logits, test_y = predict_logits(ema_model, test_loader, device=device, use_amp=use_amp)
        save_final_test_evaluation(
            exp_id=exp_id,
            tag=tag,
            domain="domain_b",
            uses_unlabeled_pool=True,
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
