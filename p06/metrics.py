"""Evaluation metrics, ECE, temperature scaling, and paired bootstrap tests."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import optimize
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute 15-bin Expected Calibration Error (Guo et al., 2017)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0:
        return 0.0

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    probs: np.ndarray,
    classes: Sequence[str],
    n_ece_bins: int = 15,
) -> Dict[str, Any]:
    """Compute full classification and calibration metrics from probabilities."""
    y = np.asarray(y_true, dtype=np.int64)
    p_raw = np.asarray(probs, dtype=np.float64)
    row_sums = np.sum(p_raw, axis=1, keepdims=True)
    if np.allclose(row_sums, 1.0, atol=1e-6) and np.all(p_raw >= 0.0):
        p = p_raw
    else:
        p = np.clip(p_raw, 1e-12, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)

    k = len(classes)
    label_ids = list(range(k))
    preds = np.argmax(p, axis=1)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y, preds, labels=label_ids, average=None, zero_division=0
    )
    cm = confusion_matrix(y, preds, labels=label_ids)

    try:
        auroc_ovr = float(
            roc_auc_score(y, p, multi_class="ovr", average="macro", labels=label_ids)
        )
    except ValueError:
        auroc_ovr = float("nan")

    nll = float(log_loss(y, np.clip(p, 1e-12, 1.0), labels=label_ids))
    ece = compute_ece(y, p, n_bins=n_ece_bins)

    per_class = {
        str(classes[i]): {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i in range(k)
    }

    return {
        "macro_f1": float(f1_score(y, preds, labels=label_ids, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "accuracy": float(accuracy_score(y, preds)),
        "auroc_ovr": auroc_ovr,
        "ece": ece,
        "nll": nll,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit positive scalar temperature T on validation logits by minimizing NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)

    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        p = softmax_np(logits / t)
        p_true = np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = optimize.minimize(_nll, x0=np.array([0.0]), bounds=[(-3.0, 2.5)], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to logits and return probabilities."""
    return softmax_np(np.asarray(logits, dtype=np.float64) / float(temperature))


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 3,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric percentile 95% bootstrap CI for macro-F1."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(n_classes))
    point = float(f1_score(y, p, labels=labels, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot[b] = f1_score(y[idx], p[idx], labels=labels, average="macro", zero_division=0)

    return {
        "point": point,
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "std": float(np.std(boot, ddof=1)),
        "n_resamples": int(n_resamples),
    }


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_classes: int = 3,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap comparing configuration B minus A on identical resamples."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    labels = list(range(n_classes))

    f1_a = float(f1_score(y, pa, labels=labels, average="macro", zero_division=0))
    f1_b = float(f1_score(y, pb, labels=labels, average="macro", zero_division=0))
    diff_obs = f1_b - f1_a

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        sa = f1_score(y[idx], pa[idx], labels=labels, average="macro", zero_division=0)
        sb = f1_score(y[idx], pb[idx], labels=labels, average="macro", zero_division=0)
        diffs[b] = sb - sa

    # Two-sided bootstrap p-value around null diff=0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "macro_f1_a": f1_a,
        "macro_f1_b": f1_b,
        "diff_b_minus_a": float(diff_obs),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_value_two_sided": p_two_sided,
        "n_resamples": int(n_resamples),
    }
