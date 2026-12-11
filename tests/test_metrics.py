"""Unit tests for metrics, ECE calibration, temperature scaling, and bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from p06.metrics import (
    apply_temperature,
    bootstrap_macro_f1_ci,
    compute_ece,
    compute_metrics,
    fit_temperature,
    paired_bootstrap_macro_f1,
)


def test_metrics_match_sklearn() -> None:
    classes = ["NORMAL", "BACTERIA", "VIRUS"]
    y_true = np.array([0, 0, 1, 1, 2, 2, 1, 2, 0])
    probs = np.array(
        [
            [0.80, 0.10, 0.10],
            [0.20, 0.70, 0.10],
            [0.10, 0.75, 0.15],
            [0.15, 0.65, 0.20],
            [0.05, 0.25, 0.70],
            [0.10, 0.55, 0.35],
            [0.20, 0.60, 0.20],
            [0.15, 0.20, 0.65],
            [0.70, 0.20, 0.10],
        ]
    )
    res = compute_metrics(y_true, probs, classes)
    preds = np.argmax(probs, axis=1)

    assert res["macro_f1"] == pytest.approx(f1_score(y_true, preds, average="macro"), abs=1e-12)
    assert res["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y_true, preds), abs=1e-12)
    assert res["accuracy"] == pytest.approx(accuracy_score(y_true, preds), abs=1e-12)
    assert res["auroc_ovr"] == pytest.approx(
        roc_auc_score(y_true, probs, multi_class="ovr", average="macro"), abs=1e-12
    )


def test_ece_zero_for_perfect_calibration() -> None:
    # 10 samples at confidence 0.8 (8 correct, 2 wrong -> acc=0.8) and 10 at 0.6 (6 correct, 4 wrong -> acc=0.6)
    y_true = np.array([0] * 8 + [1] * 2 + [0] * 6 + [2] * 4)
    probs = np.vstack(
        [
            np.tile([0.80, 0.10, 0.10], (10, 1)),
            np.tile([0.60, 0.20, 0.20], (10, 1)),
        ]
    )
    assert compute_ece(y_true, probs, n_bins=15) == pytest.approx(0.0, abs=1e-12)


def test_temperature_scaling_preserves_argmax_and_improves_overconfident_nll() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=120)
    logits = np.zeros((120, 3), dtype=np.float64)
    for i in range(120):
        logits[i, y[i]] = 6.0 if i % 4 != 0 else -3.0
    logits += rng.normal(0.0, 0.5, size=logits.shape)

    t = fit_temperature(logits, y)
    assert t > 1.0
    cal_probs = apply_temperature(logits, t)
    assert np.array_equal(np.argmax(logits, axis=1), np.argmax(cal_probs, axis=1))

    m_raw = compute_metrics(y, np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True), ["0", "1", "2"])
    m_cal = compute_metrics(y, cal_probs, ["0", "1", "2"])
    assert m_cal["nll"] <= m_raw["nll"]


def test_bootstrap_and_paired_bootstrap() -> None:
    y = np.array([0, 1, 2] * 20)
    pa = np.where(np.arange(60) % 5 == 0, (y + 1) % 3, y)
    pb = y.copy()
    ci = bootstrap_macro_f1_ci(y, pa, n_classes=3, n_resamples=200, seed=42)
    assert 0.0 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.0

    paired = paired_bootstrap_macro_f1(y, pa, pb, n_classes=3, n_resamples=200, seed=42)
    assert paired["diff_b_minus_a"] > 0.0
    assert paired["ci_low"] > 0.0
