"""Unit tests verifying --final test-set guard refuses duplicate reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from p06.train import save_final_test_evaluation


def test_final_test_guard_refuses_duplicate_read(tmp_path: Path) -> None:
    val_logits = np.array([[2.0, 0.1, -1.0], [-1.0, 2.0, 0.2], [0.0, 0.2, 1.8]])
    val_labels = np.array([0, 1, 2])
    test_logits = np.array([[1.5, 0.2, -0.5], [-0.4, 2.1, 0.0], [0.1, 0.1, 1.9]] * 5)
    test_labels = np.array([0, 1, 2] * 5)

    out = save_final_test_evaluation(
        exp_id="E1",
        tag="E1",
        domain="domain_a",
        uses_unlabeled_pool=False,
        seed=42,
        cfg={"arch": "baseline_cnn"},
        classes=["NORMAL", "BACTERIA", "VIRUS"],
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        repo_root=tmp_path,
        runtime_meta={"git_commit": "test"},
        force_retest=False,
    )
    assert (tmp_path / "results" / "final" / "domain_a" / "E1_seed42.json").is_file()
    log_text = (tmp_path / "results" / "test_access.log").read_text(encoding="utf-8")
    assert "exp=E1\tseed=42" in log_text
    assert out["n_test_samples"] == 15

    with pytest.raises(RuntimeError, match="Refusing duplicate test read"):
        save_final_test_evaluation(
            exp_id="E1",
            tag="E1",
            domain="domain_a",
            uses_unlabeled_pool=False,
            seed=42,
            cfg={"arch": "baseline_cnn"},
            classes=["NORMAL", "BACTERIA", "VIRUS"],
            val_logits=val_logits,
            val_labels=val_labels,
            test_logits=test_logits,
            test_labels=test_labels,
            repo_root=tmp_path,
            runtime_meta={"git_commit": "test"},
            force_retest=False,
        )
