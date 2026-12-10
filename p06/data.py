"""Data loading and deterministic stratified nested subset construction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from medimeta import MedIMeta
from torchvision.transforms import v2

DATASET_ID = "pneumonia"
TASK_NAME = "disease class"
SEEDS: Tuple[int, ...] = (42, 123, 2026)
DEFAULT_FRACTIONS: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)


def resolve_medimeta_data_path(
    data_path: str | Path,
    dataset_id: str = DATASET_ID,
) -> Path:
    """Validate that `data_path` is a MedIMeta root containing `<dataset_id>/info.yaml`.

    If `data_path` points directly to the raw dataset directory (containing `info.yaml`
    at its root rather than under `<dataset_id>/`), raise a clear error directing the
    caller to the MedIMeta root (e.g. `data_medimeta/`).
    """
    root = Path(data_path)
    expected = root / dataset_id / "info.yaml"
    if expected.is_file():
        return root

    direct_info = root / "info.yaml"
    if direct_info.is_file():
        raise FileNotFoundError(
            f"'{root}' contains 'info.yaml' directly rather than under '{dataset_id}/'. "
            f"Pass the parent MedIMeta root directory (e.g. 'data_medimeta') so "
            f"'{dataset_id}/info.yaml' exists."
        )

    raise FileNotFoundError(
        f"Could not find MedIMeta dataset '{dataset_id}' at '{expected}'."
    )


def _extract_label_indices(raw_labels: np.ndarray) -> np.ndarray:
    """Convert MedIMeta label array (1D integer or 2D one-hot) to 1D int64 class IDs."""
    arr = np.asarray(raw_labels)
    if arr.ndim == 1:
        return arr.astype(np.int64, copy=False)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0].astype(np.int64, copy=False)
        return np.argmax(arr, axis=1).astype(np.int64)
    raise ValueError(f"Unsupported label array shape: {arr.shape}")


def load_split_tensors(
    data_path: str | Path,
    split: Optional[str] = None,
    original_split: Optional[str] = None,
    task_name: str = TASK_NAME,
    dataset_id: str = DATASET_ID,
    use_hdf5: bool = True,
) -> Tuple[torch.Tensor, np.ndarray, List[str]]:
    """Load an entire MedIMeta split into RAM as uint8 tensors and int64 labels.

    Loading once avoids sharing open h5py file handles across multi-worker DataLoaders.
    Exactly one of `split` or `original_split` must be provided.
    """
    if (split is None) == (original_split is None):
        raise ValueError("Provide exactly one of `split` or `original_split`.")

    root = resolve_medimeta_data_path(data_path, dataset_id=dataset_id)
    ds = MedIMeta(
        data_path=str(root),
        dataset_id=dataset_id,
        task_name=task_name,
        split=split,
        original_split=original_split,
        transform=v2.PILToTensor(),
        use_hdf5=use_hdf5,
    )

    n = len(ds)
    if n == 0:
        raise RuntimeError(
            f"Empty dataset for dataset_id={dataset_id!r}, task_name={task_name!r}, "
            f"split={split!r}, original_split={original_split!r}."
        )

    first_img, _ = ds[0]
    if not isinstance(first_img, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor from PILToTensor, got {type(first_img)}.")

    images = torch.empty((n, *first_img.shape), dtype=torch.uint8)
    images[0] = first_img.to(torch.uint8)
    labels_from_items = np.empty(n, dtype=np.int64)

    for idx in range(n):
        img, lbl = ds[idx]
        if idx > 0:
            images[idx] = img.to(torch.uint8)
        lbl_t = torch.as_tensor(lbl)
        if lbl_t.ndim == 0:
            labels_from_items[idx] = int(lbl_t.item())
        elif lbl_t.numel() == 1:
            labels_from_items[idx] = int(lbl_t.reshape(()).item())
        else:
            labels_from_items[idx] = int(torch.argmax(lbl_t).item())

    ds_labels = _extract_label_indices(ds.labels)
    if not np.array_equal(ds_labels, labels_from_items):
        raise ValueError("Mismatch between `ds.labels` and per-item label tensors.")

    if isinstance(ds.classes, dict):
        classes = [str(ds.classes[k]) for k in sorted(ds.classes.keys())]
    else:
        classes = [str(c) for c in ds.classes]

    # Close any open HDF5 handle kept by MedIMeta.
    hdf5_ds = getattr(ds, "hdf5_images", None)
    if hdf5_ds is not None and getattr(hdf5_ds, "file", None) is not None:
        try:
            hdf5_ds.file.close()
        except Exception:
            pass
    for attr in ("_hdf5_file", "hdf5_file", "h5_file"):
        handle = getattr(ds, attr, None)
        if handle is not None and hasattr(handle, "close"):
            try:
                handle.close()
            except Exception:
                pass

    return images, ds_labels, classes


def make_nested_stratified_subsets(
    labels: Sequence[int] | np.ndarray,
    fractions: Iterable[float] = DEFAULT_FRACTIONS,
    seed: int = 42,
) -> Dict[float, np.ndarray]:
    """Build deterministic, stratified, nested index subsets for one split.

    For each class, a single RNG permutation is generated from `seed`. Each fraction
    takes a prefix of that permutation, guaranteeing `S(f1) subseteq S(f2)` whenever
    `f1 <= f2` under the same seed.
    """
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("`labels` must be a non-empty 1D array.")

    frac_list = sorted(float(f) for f in fractions)
    for f in frac_list:
        if not (0.0 < f <= 1.0):
            raise ValueError(f"Fraction must be in (0, 1], got {f}.")

    rng = np.random.default_rng(seed)
    class_perms: Dict[int, np.ndarray] = {}
    for cls_id in np.unique(y):
        cls_indices = np.flatnonzero(y == cls_id)
        class_perms[int(cls_id)] = rng.permutation(cls_indices)

    subsets: Dict[float, np.ndarray] = {}
    for frac in frac_list:
        picked: List[np.ndarray] = []
        for cls_id, perm in class_perms.items():
            n_c = len(perm)
            if np.isclose(frac, 1.0):
                k = n_c
            else:
                k = max(1, min(n_c, int(round(frac * n_c))))
            picked.append(perm[:k])
        subsets[frac] = np.sort(np.concatenate(picked).astype(np.int64))

    return subsets


def get_labeled_unlabeled_split(
    labels: Sequence[int] | np.ndarray,
    fraction: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return disjoint `(labeled_indices, unlabeled_indices)` partitioning `labels`."""
    y = np.asarray(labels, dtype=np.int64)
    subsets = make_nested_stratified_subsets(y, fractions=(fraction,), seed=seed)
    labeled_idx = subsets[float(fraction)]
    mask = np.ones(len(y), dtype=bool)
    mask[labeled_idx] = False
    unlabeled_idx = np.flatnonzero(mask).astype(np.int64)
    return labeled_idx, unlabeled_idx
