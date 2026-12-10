"""Unit tests for MedIMeta loading, Gate 0 verification, and stratified subsets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from p06.data import (
    DATASET_ID,
    SEEDS,
    TASK_NAME,
    get_labeled_unlabeled_split,
    load_split_tensors,
    make_nested_stratified_subsets,
    resolve_medimeta_data_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data"
MEDIMETA_ROOT = REPO_ROOT / "data_medimeta"


def test_resolve_medimeta_data_path() -> None:
    resolved = resolve_medimeta_data_path(MEDIMETA_ROOT)
    assert resolved == MEDIMETA_ROOT

    with pytest.raises(FileNotFoundError, match="info.yaml"):
        resolve_medimeta_data_path(RAW_DATA_DIR)


def test_gate0_splits_and_class_order() -> None:
    with (RAW_DATA_DIR / "info.yaml").open("r", encoding="utf-8") as f:
        info = yaml.safe_load(f)

    expected_splits = info["splits_num_samples"]
    disease_task = next(t for t in info["tasks"] if t["task_name"] == TASK_NAME)
    expected_classes = [disease_task["labels"][i] for i in sorted(disease_task["labels"])]

    assert expected_classes == ["NORMAL", "BACTERIA", "VIRUS"]

    observed_classes = None
    for split_name, expected_n in expected_splits.items():
        images, labels, classes = load_split_tensors(
            MEDIMETA_ROOT,
            split=split_name,
            task_name=TASK_NAME,
            dataset_id=DATASET_ID,
        )
        assert images.shape == (expected_n, 1, 224, 224)
        assert str(images.dtype) == "torch.uint8"
        assert labels.shape == (expected_n,)
        assert labels.dtype == np.int64
        assert set(np.unique(labels).tolist()).issubset({0, 1, 2})
        assert classes == expected_classes
        if observed_classes is None:
            observed_classes = classes
        else:
            assert classes == observed_classes


@pytest.mark.parametrize("seed", SEEDS)
def test_nested_stratified_subsets_and_partition(seed: int) -> None:
    _, train_labels, _ = load_split_tensors(
        MEDIMETA_ROOT,
        split="train",
        task_name=TASK_NAME,
        dataset_id=DATASET_ID,
    )
    subsets_a = make_nested_stratified_subsets(train_labels, seed=seed)
    subsets_b = make_nested_stratified_subsets(train_labels, seed=seed)

    fracs = sorted(subsets_a.keys())
    assert fracs == [0.10, 0.25, 0.50, 1.00]

    # Seed determinism and strict nestedness
    for f in fracs:
        assert np.array_equal(subsets_a[f], subsets_b[f])

    for f_small, f_large in zip(fracs[:-1], fracs[1:]):
        assert set(subsets_a[f_small].tolist()).issubset(set(subsets_a[f_large].tolist()))

    assert len(subsets_a[1.00]) == len(train_labels)
    assert np.array_equal(subsets_a[1.00], np.arange(len(train_labels), dtype=np.int64))

    # Stratification exact counts for 25%
    labeled_25, unlabeled_75 = get_labeled_unlabeled_split(train_labels, fraction=0.25, seed=seed)
    assert np.array_equal(labeled_25, subsets_a[0.25])
    assert len(np.intersect1d(labeled_25, unlabeled_75)) == 0
    union = np.sort(np.concatenate([labeled_25, unlabeled_75]))
    assert np.array_equal(union, np.arange(len(train_labels), dtype=np.int64))

    for cls_id in np.unique(train_labels):
        full_count = int(np.sum(train_labels == cls_id))
        sub_count = int(np.sum(train_labels[labeled_25] == cls_id))
        expected_count = max(1, min(full_count, int(round(0.25 * full_count))))
        assert sub_count == expected_count


def test_different_seeds_produce_different_subsets() -> None:
    _, train_labels, _ = load_split_tensors(
        MEDIMETA_ROOT,
        split="train",
        task_name=TASK_NAME,
        dataset_id=DATASET_ID,
    )
    s42 = make_nested_stratified_subsets(train_labels, fractions=(0.25,), seed=42)[0.25]
    s123 = make_nested_stratified_subsets(train_labels, fractions=(0.25,), seed=123)[0.25]
    s2026 = make_nested_stratified_subsets(train_labels, fractions=(0.25,), seed=2026)[0.25]

    assert not np.array_equal(s42, s123)
    assert not np.array_equal(s42, s2026)
    assert not np.array_equal(s123, s2026)
