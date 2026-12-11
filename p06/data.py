"""Data loading and deterministic stratified nested subset construction."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from medimeta import MedIMeta
from torch.utils.data import Dataset, WeightedRandomSampler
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


def _trim_single_letterbox(img_2d: torch.Tensor, threshold: int = 3) -> torch.Tensor:
    """Trim outer black letterbox rows/columns and resize back to original HxW."""
    h, w = img_2d.shape
    row_active = img_2d.amax(dim=1) > threshold
    col_active = img_2d.amax(dim=0) > threshold
    if not row_active.any() or not col_active.any():
        return img_2d

    r_idx = torch.nonzero(row_active, as_tuple=False).squeeze(1)
    c_idx = torch.nonzero(col_active, as_tuple=False).squeeze(1)
    r0, r1 = int(r_idx[0].item()), int(r_idx[-1].item()) + 1
    c0, c1 = int(c_idx[0].item()), int(c_idx[-1].item()) + 1

    # Safety guard against pathological tiny boxes
    if (r1 - r0) * (c1 - c0) < 0.15 * (h * w):
        return img_2d
    if r0 == 0 and r1 == h and c0 == 0 and c1 == w:
        return img_2d

    cropped = img_2d[r0:r1, c0:c1].unsqueeze(0).unsqueeze(0).to(torch.float32)
    resized = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
    return resized.squeeze(0).squeeze(0).clamp(0, 255).round().to(torch.uint8)


def _norm_single_foreground(img_2d: torch.Tensor, bg_thresh: int = 2) -> torch.Tensor:
    """Normalize non-background pixel intensity per image into [1, 255] uint8."""
    fg_mask = img_2d > bg_thresh
    if int(fg_mask.sum().item()) < 16:
        return img_2d
    fg = img_2d[fg_mask].to(torch.float32)
    mean = fg.mean()
    std = fg.std(unbiased=False).clamp(min=1e-4)
    z = ((img_2d.to(torch.float32) - mean) / std).clamp(-2.5, 2.5)
    scaled = ((z + 2.5) / 5.0) * 254.0 + 1.0
    out = torch.zeros_like(img_2d, dtype=torch.uint8)
    out[fg_mask] = scaled[fg_mask].clamp(1.0, 255.0).round().to(torch.uint8)
    return out


def preprocess_images(images_u8: torch.Tensor, mode: str = "raw") -> torch.Tensor:
    """Apply deterministic preprocessing (`raw`, `letterbox_trim`, `intensity_norm`, `trim_and_norm`)."""
    if mode == "raw":
        return images_u8
    if mode not in {"letterbox_trim", "intensity_norm", "trim_and_norm"}:
        raise ValueError(f"Unknown preprocess mode: {mode!r}")

    out = images_u8.clone()
    do_trim = mode in {"letterbox_trim", "trim_and_norm"}
    do_norm = mode in {"intensity_norm", "trim_and_norm"}
    for i in range(out.shape[0]):
        img_2d = out[i, 0]
        if do_trim:
            img_2d = _trim_single_letterbox(img_2d)
        if do_norm:
            img_2d = _norm_single_foreground(img_2d)
        out[i, 0] = img_2d
    return out


def get_norm_stats(norm_mode: str, in_channels: int) -> Tuple[List[float], List[float]]:
    if norm_mode == "medimeta":
        return ([0.5] * in_channels, [0.5] * in_channels)
    if norm_mode == "imagenet":
        if in_channels == 1:
            return ([0.485], [0.229])
        return ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if norm_mode == "clip":
        if in_channels == 1:
            return ([0.48145466], [0.26862954])
        return ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.26862954])
    raise ValueError(f"Unknown norm_mode: {norm_mode!r}")


def build_transforms(
    aug_policy: str = "none",
    in_channels: int = 1,
    norm_mode: str = "medimeta",
    image_size: int = 224,
) -> v2.Compose:
    """Build CXR-safe transform pipeline operating on uint8 [1, H, W] tensors.

    Never uses vertical flips or aggressive crops that discard lung fields.
    """
    ops: List[Callable] = []
    if aug_policy == "none":
        pass
    elif aug_policy == "light":
        ops.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomAffine(
                    degrees=10.0,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                    fill=0,
                ),
                v2.ColorJitter(brightness=0.10, contrast=0.10),
            ]
        )
    elif aug_policy == "strong":
        ops.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomAffine(
                    degrees=15.0,
                    translate=(0.08, 0.08),
                    scale=(0.90, 1.10),
                    fill=0,
                ),
                v2.ColorJitter(brightness=0.25, contrast=0.25),
                v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.25),
            ]
        )
    else:
        raise ValueError(f"Unknown aug_policy: {aug_policy!r}")

    if image_size != 224:
        ops.append(v2.Resize((image_size, image_size), antialias=True))

    if in_channels == 3:
        ops.append(v2.Lambda(lambda x: x.expand(3, -1, -1)))
    elif in_channels != 1:
        raise ValueError(f"Unsupported in_channels={in_channels}")

    ops.append(v2.ToDtype(torch.float32, scale=True))
    if aug_policy == "strong":
        ops.append(v2.RandomErasing(p=0.20, scale=(0.02, 0.08), value=0.0))

    mean, std = get_norm_stats(norm_mode, in_channels)
    ops.append(v2.Normalize(mean=mean, std=std))
    return v2.Compose(ops)


class PneumoniaTensorDataset(Dataset):
    """In-RAM tensor dataset wrapping a split or indexed subset."""

    def __init__(
        self,
        images_u8: torch.Tensor,
        labels: np.ndarray,
        transform: Optional[Callable] = None,
        indices: Optional[np.ndarray] = None,
    ) -> None:
        if indices is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            self.images = images_u8[idx_t]
            self.labels = torch.as_tensor(np.asarray(labels)[indices], dtype=torch.long)
        else:
            self.images = images_u8
            self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class WeakStrongUnlabeledDataset(Dataset):
    """Unlabeled-only dataset returning `(weak_view, strong_view)`. Never accepts labels."""

    def __init__(
        self,
        images_u8: torch.Tensor,
        indices: np.ndarray,
        weak_transform: Callable,
        strong_transform: Callable,
    ) -> None:
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        self.images = images_u8[idx_t]
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        return self.weak_transform(img), self.strong_transform(img)


def make_stratified_sampler(labels_subset: np.ndarray) -> WeightedRandomSampler:
    """Create class-balanced WeightedRandomSampler for labeled training batches."""
    y = np.asarray(labels_subset, dtype=np.int64)
    counts = np.bincount(y, minlength=int(y.max()) + 1).astype(np.float64)
    class_weights = np.where(counts > 0, 1.0 / counts, 0.0)
    sample_weights = torch.as_tensor(class_weights[y], dtype=torch.double)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(y), replacement=True)
