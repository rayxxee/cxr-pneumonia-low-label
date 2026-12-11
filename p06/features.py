"""Foundation-model embedding extraction, X1 linear probes, and Domain B X2 self-training."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader
from torchvision import models

from p06.data import (
    PneumoniaTensorDataset,
    build_transforms,
    get_labeled_unlabeled_split,
    load_split_tensors,
    make_nested_stratified_subsets,
    preprocess_images,
)
from p06.metrics import (
    apply_temperature,
    bootstrap_macro_f1_ci,
    compute_metrics,
    fit_temperature,
    softmax_np,
)
from p06.train import config_hash, get_runtime_metadata, save_final_test_evaluation, set_global_seed


def _load_embedding_backbone(
    backbone_name: str,
    device: torch.device,
) -> Tuple[nn.Module, str, int, Callable[[torch.Tensor], torch.Tensor]]:
    """Return `(model, norm_mode, image_size, forward_fn)` for frozen feature extraction."""
    if backbone_name == "rad_dino":
        from transformers import AutoModel

        model = AutoModel.from_pretrained("microsoft/rad-dino").to(device).eval()

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            out = model(pixel_values=x)
            return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]

        return model, "imagenet", 224, _fwd

    if backbone_name == "dinov2_base":
        from transformers import AutoModel

        model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            out = model(pixel_values=x)
            return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]

        return model, "imagenet", 224, _fwd

    if backbone_name == "biomedclip":
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        model = model.to(device).eval()

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return model.encode_image(x)

        return model, "clip", 224, _fwd

    if backbone_name == "densenet121_in":
        net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()
        net = net.to(device).eval()
        return net, "imagenet", 224, lambda x: net(x)

    if backbone_name == "resnet18_in":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        net = net.to(device).eval()
        return net, "imagenet", 224, lambda x: net(x)

    raise ValueError(f"Unsupported embedding backbone: {backbone_name!r}")


@torch.no_grad()
def get_or_extract_split_embeddings(
    backbone_name: str,
    split: str,
    preprocess_mode: str,
    data_path: Path,
    cache_dir: Path,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract and cache frozen backbone embeddings for one split (`train`, `val`, or `test`)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{backbone_name}__{preprocess_mode}__{split}.npz"

    imgs, labels, classes = load_split_tensors(data_path, split=split)
    if cache_file.is_file():
        z = np.load(cache_file, allow_pickle=False)
        return z["embeddings"], z["labels"], classes

    if preprocess_mode != "raw":
        imgs = preprocess_images(imgs, mode=preprocess_mode)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, norm_mode, img_size, fwd_fn = _load_embedding_backbone(backbone_name, device=device)
    tf = build_transforms(aug_policy="none", in_channels=3, norm_mode=norm_mode, image_size=img_size)
    ds = PneumoniaTensorDataset(imgs, labels, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    feats_list: List[np.ndarray] = []
    amp_enabled = device.type == "cuda"
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            emb = fwd_fn(x)
        feats_list.append(emb.float().cpu().numpy())

    embeddings = np.concatenate(feats_list, axis=0).astype(np.float32)
    np.savez_compressed(cache_file, embeddings=embeddings, labels=labels)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings, labels, classes


def _prepare_features(X: np.ndarray, l2_norm: bool) -> np.ndarray:
    return normalize(X, norm="l2") if l2_norm else X


def _logreg_logits(clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    scores = clf.decision_function(X)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return scores.astype(np.float64)


def run_linear_probe_experiment(
    exp_id: str,
    seed: int,
    cfg: Dict[str, Any],
    data_path: Path,
    repo_root: Path,
    final_eval: bool = False,
    force_retest: bool = False,
) -> Dict[str, Any]:
    """X1 / E10: Frozen foundation-model embeddings + validation-tuned linear probe."""
    set_global_seed(seed)
    t0 = time.perf_counter()

    backbone = str(cfg["backbone"])
    preprocess_mode = str(cfg.get("preprocess", "raw"))
    label_fraction = float(cfg.get("label_fraction", 0.25))
    cache_dir = repo_root / "cache" / "embeddings"

    X_train_all, y_train_all, classes = get_or_extract_split_embeddings(
        backbone, "train", preprocess_mode, data_path, cache_dir
    )
    X_val, y_val, _ = get_or_extract_split_embeddings(
        backbone, "val", preprocess_mode, data_path, cache_dir
    )

    subsets = make_nested_stratified_subsets(y_train_all, fractions=(label_fraction,), seed=seed)
    tr_idx = subsets[label_fraction]
    X_tr = X_train_all[tr_idx]
    y_tr = y_train_all[tr_idx]

    c_grid = cfg.get("c_grid", [0.01, 0.1, 1.0, 10.0, 50.0])
    cw_grid = cfg.get("class_weight_grid", [None, "balanced"])
    l2_grid = cfg.get("l2_norm_grid", [True, False])

    tuning_trials: List[Dict[str, Any]] = []
    best_score = -1.0
    best_params: Dict[str, Any] = {}
    best_clf: Optional[LogisticRegression] = None
    best_val_logits: Optional[np.ndarray] = None

    for l2_norm in l2_grid:
        X_tr_p = _prepare_features(X_tr, bool(l2_norm))
        X_va_p = _prepare_features(X_val, bool(l2_norm))
        for cw in cw_grid:
            for c_val in c_grid:
                clf = LogisticRegression(
                    C=float(c_val),
                    class_weight=cw,
                    max_iter=3000,
                    random_state=seed,
                )
                clf.fit(X_tr_p, y_tr)
                v_logits = _logreg_logits(clf, X_va_p)
                v_m = compute_metrics(y_val, softmax_np(v_logits), classes)
                trial = {
                    "C": float(c_val),
                    "class_weight": cw,
                    "l2_norm": bool(l2_norm),
                    "val_macro_f1": v_m["macro_f1"],
                    "val_balanced_accuracy": v_m["balanced_accuracy"],
                    "val_ece": v_m["ece"],
                }
                tuning_trials.append(trial)
                if v_m["macro_f1"] > best_score:
                    best_score = v_m["macro_f1"]
                    best_params = {"C": float(c_val), "class_weight": cw, "l2_norm": bool(l2_norm)}
                    best_clf = clf
                    best_val_logits = v_logits

    assert best_clf is not None and best_val_logits is not None
    X_tr_best = _prepare_features(X_tr, best_params["l2_norm"])
    tr_logits = _logreg_logits(best_clf, X_tr_best)
    tr_metrics = compute_metrics(y_tr, softmax_np(tr_logits), classes)
    val_probs = softmax_np(best_val_logits)
    val_metrics = compute_metrics(y_val, val_probs, classes)
    temperature = fit_temperature(best_val_logits, y_val)
    val_metrics_cal = compute_metrics(y_val, apply_temperature(best_val_logits, temperature), classes)

    runtime_meta = get_runtime_metadata(repo_root)
    runtime_meta["total_train_sec"] = round(time.perf_counter() - t0, 3)

    tag = cfg.get("result_tag", exp_id)
    results_dir = repo_root / "results" / str(cfg.get("domain", "domain_a"))
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{tag}_seed{seed}.json"

    payload: Dict[str, Any] = {
        "exp_id": exp_id,
        "result_tag": tag,
        "domain": cfg.get("domain", "domain_a"),
        "uses_unlabeled_pool": False,
        "seed": seed,
        "backbone": backbone,
        "embedding_dim": int(X_train_all.shape[1]),
        "preprocess": preprocess_mode,
        "label_fraction": label_fraction,
        "n_train_samples": int(len(tr_idx)),
        "n_val_samples": int(len(y_val)),
        "classes": classes,
        "config": cfg,
        "config_hash": config_hash(cfg),
        "best_probe_params": best_params,
        "tuning_trials": tuning_trials,
        "runtime": runtime_meta,
        "train_metrics": tr_metrics,
        "val_metrics": val_metrics,
        "val_temperature": temperature,
        "val_metrics_calibrated": val_metrics_cal,
        "val_bootstrap_macro_f1": bootstrap_macro_f1_ci(
            y_val, np.argmax(val_probs, axis=1), n_classes=len(classes)
        ),
        "val_logits": best_val_logits.tolist(),
        "val_labels": y_val.tolist(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if final_eval:
        X_test, y_test, _ = get_or_extract_split_embeddings(
            backbone, "test", preprocess_mode, data_path, cache_dir
        )
        X_te_best = _prepare_features(X_test, best_params["l2_norm"])
        test_logits = _logreg_logits(best_clf, X_te_best)
        save_final_test_evaluation(
            exp_id=exp_id,
            tag=tag,
            domain=str(cfg.get("domain", "domain_a")),
            uses_unlabeled_pool=False,
            seed=seed,
            cfg=cfg,
            classes=classes,
            val_logits=best_val_logits,
            val_labels=y_val,
            test_logits=test_logits,
            test_labels=y_test,
            repo_root=repo_root,
            runtime_meta=runtime_meta,
            force_retest=force_retest,
        )

    return payload


def run_embedding_self_training_core(
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    classes: List[str],
    c_val: float = 1.0,
    l2_norm: bool = True,
    n_rounds: int = 5,
    conf_threshold: float = 0.75,
    unlabeled_weight: float = 0.5,
    seed: int = 42,
    diagnostic_hook: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], None]] = None,
) -> Tuple[LogisticRegression, np.ndarray, List[Dict[str, Any]], int]:
    """Domain B (X2): Class-balanced self-training on frozen embeddings.

    Strictly receives NO unlabeled labels in its signature or algorithm.
    `diagnostic_hook(round_idx, selected_mask, pseudo_labels, pred_probs)` is read-only.
    """
    X_l = _prepare_features(X_labeled, l2_norm)
    X_u = _prepare_features(X_unlabeled, l2_norm)
    X_v = _prepare_features(X_val, l2_norm)

    k = len(classes)
    counts = np.bincount(y_labeled, minlength=k).astype(np.float64)
    prior = counts / counts.sum()

    clf = LogisticRegression(C=float(c_val), class_weight="balanced", max_iter=3000, random_state=seed)
    clf.fit(X_l, y_labeled)
    best_clf = clf
    best_val_logits = _logreg_logits(clf, X_v)
    best_val_m = compute_metrics(y_val, softmax_np(best_val_logits), classes)
    best_round = 0

    history: List[Dict[str, Any]] = [
        {
            "round": 0,
            "n_pseudo": 0,
            "val_macro_f1": best_val_m["macro_f1"],
            "val_balanced_accuracy": best_val_m["balanced_accuracy"],
        }
    ]

    for rnd in range(1, n_rounds + 1):
        u_probs = softmax_np(_logreg_logits(clf, X_u))
        u_preds = np.argmax(u_probs, axis=1)
        u_conf = np.max(u_probs, axis=1)

        # Class-balanced quota proportional to labeled prior, expanding each round
        target_total = int(round((rnd / n_rounds) * len(X_u)))
        selected_mask = np.zeros(len(X_u), dtype=bool)
        for cls_id in range(k):
            quota_c = max(1, int(round(target_total * prior[cls_id])))
            cand_idx = np.flatnonzero((u_preds == cls_id) & (u_conf >= conf_threshold))
            if len(cand_idx) == 0:
                continue
            order = cand_idx[np.argsort(-u_conf[cand_idx])]
            chosen = order[:quota_c]
            selected_mask[chosen] = True

        if diagnostic_hook is not None:
            diagnostic_hook(rnd, selected_mask, u_preds, u_probs)

        n_sel = int(np.sum(selected_mask))
        if n_sel == 0:
            break

        X_comb = np.vstack([X_l, X_u[selected_mask]])
        y_comb = np.concatenate([y_labeled, u_preds[selected_mask]])
        sample_w = np.concatenate(
            [np.ones(len(y_labeled), dtype=np.float64), np.full(n_sel, unlabeled_weight, dtype=np.float64)]
        )

        clf = LogisticRegression(C=float(c_val), class_weight="balanced", max_iter=3000, random_state=seed)
        clf.fit(X_comb, y_comb, sample_weight=sample_w)

        v_logits = _logreg_logits(clf, X_v)
        v_m = compute_metrics(y_val, softmax_np(v_logits), classes)
        history.append(
            {
                "round": rnd,
                "n_pseudo": n_sel,
                "mask_rate": float(n_sel / len(X_u)),
                "pseudo_class_counts": {classes[c]: int(np.sum(u_preds[selected_mask] == c)) for c in range(k)},
                "val_macro_f1": v_m["macro_f1"],
                "val_balanced_accuracy": v_m["balanced_accuracy"],
            }
        )
        if v_m["macro_f1"] > best_val_m["macro_f1"]:
            best_val_m = v_m
            best_val_logits = v_logits
            best_clf = clf
            best_round = rnd

    return best_clf, best_val_logits, history, best_round


def run_x2_self_training_experiment(
    exp_id: str,
    seed: int,
    cfg: Dict[str, Any],
    data_path: Path,
    repo_root: Path,
    final_eval: bool = False,
    force_retest: bool = False,
) -> Dict[str, Any]:
    """Domain B (X2): Run class-balanced self-training on frozen foundation embeddings."""
    set_global_seed(seed)
    t0 = time.perf_counter()

    backbone = str(cfg["backbone"])
    preprocess_mode = str(cfg.get("preprocess", "raw"))
    label_fraction = float(cfg.get("label_fraction", 0.25))
    cache_dir = repo_root / "cache" / "embeddings"

    X_train_all, y_train_all, classes = get_or_extract_split_embeddings(
        backbone, "train", preprocess_mode, data_path, cache_dir
    )
    X_val, y_val, _ = get_or_extract_split_embeddings(
        backbone, "val", preprocess_mode, data_path, cache_dir
    )

    labeled_idx, unlabeled_idx = get_labeled_unlabeled_split(
        y_train_all, fraction=label_fraction, seed=seed
    )
    X_l, y_l = X_train_all[labeled_idx], y_train_all[labeled_idx]
    X_u = X_train_all[unlabeled_idx]
    y_u_hidden_diag_only = y_train_all[unlabeled_idx]

    diag_log: List[Dict[str, Any]] = []
    b_idx = classes.index("BACTERIA") if "BACTERIA" in classes else 1
    v_idx = classes.index("VIRUS") if "VIRUS" in classes else 2

    def _diag_hook(rnd: int, sel_mask: np.ndarray, pseudo_y: np.ndarray, _probs: np.ndarray) -> None:
        n_sel = int(np.sum(sel_mask))
        if n_sel == 0:
            diag_log.append({"round": rnd, "mask_rate": 0.0, "pseudo_acc": None})
            return
        y_true_sel = y_u_hidden_diag_only[sel_mask]
        y_pred_sel = pseudo_y[sel_mask]
        bv_b_as_v = int(np.sum((y_true_sel == b_idx) & (y_pred_sel == v_idx)))
        bv_v_as_b = int(np.sum((y_true_sel == v_idx) & (y_pred_sel == b_idx)))
        diag_log.append(
            {
                "round": rnd,
                "n_selected": n_sel,
                "mask_rate": float(n_sel / len(y_u_hidden_diag_only)),
                "pseudo_acc": float(np.mean(y_true_sel == y_pred_sel)),
                "pred_class_hist": {classes[c]: int(np.sum(y_pred_sel == c)) for c in range(len(classes))},
                "bacteria_as_virus": bv_b_as_v,
                "virus_as_bacteria": bv_v_as_b,
            }
        )

    best_clf, best_val_logits, history, best_round = run_embedding_self_training_core(
        X_labeled=X_l,
        y_labeled=y_l,
        X_unlabeled=X_u,
        X_val=X_val,
        y_val=y_val,
        classes=classes,
        c_val=float(cfg.get("C", 1.0)),
        l2_norm=bool(cfg.get("l2_norm", True)),
        n_rounds=int(cfg.get("n_rounds", 5)),
        conf_threshold=float(cfg.get("conf_threshold", 0.75)),
        unlabeled_weight=float(cfg.get("unlabeled_weight", 0.5)),
        seed=seed,
        diagnostic_hook=_diag_hook,
    )

    val_probs = softmax_np(best_val_logits)
    val_metrics = compute_metrics(y_val, val_probs, classes)
    temperature = fit_temperature(best_val_logits, y_val)
    val_metrics_cal = compute_metrics(y_val, apply_temperature(best_val_logits, temperature), classes)

    runtime_meta = get_runtime_metadata(repo_root)
    runtime_meta["total_train_sec"] = round(time.perf_counter() - t0, 3)

    tag = cfg.get("result_tag", exp_id)
    results_dir = repo_root / "results" / "domain_b"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{tag}_seed{seed}.json"

    payload: Dict[str, Any] = {
        "exp_id": exp_id,
        "result_tag": tag,
        "domain": "domain_b",
        "uses_unlabeled_pool": True,
        "seed": seed,
        "backbone": backbone,
        "preprocess": preprocess_mode,
        "label_fraction": label_fraction,
        "n_labeled_samples": int(len(labeled_idx)),
        "n_unlabeled_samples": int(len(unlabeled_idx)),
        "n_val_samples": int(len(y_val)),
        "classes": classes,
        "config": cfg,
        "config_hash": config_hash(cfg),
        "best_round": best_round,
        "runtime": runtime_meta,
        "val_metrics": val_metrics,
        "val_temperature": temperature,
        "val_metrics_calibrated": val_metrics_cal,
        "val_bootstrap_macro_f1": bootstrap_macro_f1_ci(
            y_val, np.argmax(val_probs, axis=1), n_classes=len(classes)
        ),
        "history": history,
        "pseudo_label_diagnostics_hidden_eval_only": diag_log,
        "val_logits": best_val_logits.tolist(),
        "val_labels": y_val.tolist(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if final_eval:
        X_test, y_test, _ = get_or_extract_split_embeddings(
            backbone, "test", preprocess_mode, data_path, cache_dir
        )
        X_te = _prepare_features(X_test, bool(cfg.get("l2_norm", True)))
        test_logits = _logreg_logits(best_clf, X_te)
        save_final_test_evaluation(
            exp_id=exp_id,
            tag=tag,
            domain="domain_b",
            uses_unlabeled_pool=True,
            seed=seed,
            cfg=cfg,
            classes=classes,
            val_logits=best_val_logits,
            val_labels=y_val,
            test_logits=test_logits,
            test_labels=y_test,
            repo_root=repo_root,
            runtime_meta=runtime_meta,
            force_retest=force_retest,
        )

    return payload
