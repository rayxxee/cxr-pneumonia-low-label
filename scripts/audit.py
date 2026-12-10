"""Phase 1 dataset study for MedIMeta Pediatric Pneumonia (3-class `disease class`).

Produces:
- results/data_audit.json
- reports/data_audit.md
- reports/figs/*.png

Never fits or evaluates any probe on the test split. Never visually renders test images.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import imagehash
import matplotlib
import numpy as np
import pandas as pd
import yaml
from medimeta import MedIMeta
from PIL import Image
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.data import (  # noqa: E402
    DATASET_ID,
    SEEDS,
    TASK_NAME,
    load_split_tensors,
    make_nested_stratified_subsets,
)

RAW_DATA_DIR = REPO_ROOT / "data"
MEDIMETA_ROOT = REPO_ROOT / "data_medimeta"
RESULTS_JSON = REPO_ROOT / "results" / "data_audit.json"
REPORT_MD = REPO_ROOT / "reports" / "data_audit.md"
FIGS_DIR = REPO_ROOT / "reports" / "figs"

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _parse_size_tuple(val: str) -> Tuple[int, int]:
    parsed = ast.literal_eval(str(val))
    return int(parsed[0]), int(parsed[1])


def _compute_class_counts(labels: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    n = int(len(labels))
    counts = {cls: int(np.sum(labels == idx)) for idx, cls in enumerate(classes)}
    props = {cls: float(counts[cls] / n) if n > 0 else 0.0 for cls in classes}
    nonzero = [c for c in counts.values() if c > 0]
    imbalance_ratio = float(max(counts.values()) / min(nonzero)) if nonzero else float("nan")
    return {
        "total": n,
        "counts": counts,
        "proportions": props,
        "imbalance_ratio_max_min": imbalance_ratio,
    }


def _chi2_between_splits(
    counts_a: List[int], counts_b: List[int]
) -> Dict[str, float]:
    table = np.array([counts_a, counts_b], dtype=np.int64)
    chi2, p_val, dof, _ = stats.chi2_contingency(table, correction=False)
    n_total = int(table.sum())
    cramers_v = float(np.sqrt(chi2 / (n_total * (min(table.shape) - 1)))) if n_total > 0 else 0.0
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "cramers_v": cramers_v,
    }


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa = set(map(int, a.tolist()))
    sb = set(map(int, b.tolist()))
    return float(len(sa & sb) / len(sa | sb)) if (sa or sb) else 1.0


def _pixel_stats_for_subset(imgs_u8: np.ndarray) -> Dict[str, float]:
    # Exact pixel-level stats via chunked 256-bin histogram (avoids int64 copy of full split)
    n = imgs_u8.shape[0]
    hist = np.zeros(256, dtype=np.float64)
    img_means = np.empty(n, dtype=np.float64)
    img_stds = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, 512):
        i1 = min(n, i0 + 512)
        hist += np.bincount(imgs_u8[i0:i1].reshape(-1), minlength=256)
        chunk = imgs_u8[i0:i1].astype(np.float32)
        img_means[i0:i1] = chunk.mean(axis=(1, 2))
        img_stds[i0:i1] = chunk.std(axis=(1, 2))

    total_px = float(hist.sum())
    vals = np.arange(256, dtype=np.float64)
    mean = float((hist * vals).sum() / total_px)
    var = float((hist * ((vals - mean) ** 2)).sum() / total_px)
    std = float(np.sqrt(var))

    cdf = np.cumsum(hist) / total_px
    # Exact discrete quantiles matching sorted uint8 empirical distribution
    q05, q25, q50, q75, q95 = [
        float(np.searchsorted(cdf, q, side="left")) for q in (0.05, 0.25, 0.50, 0.75, 0.95)
    ]

    return {
        "n_images": int(n),
        "pixel_mean": mean,
        "pixel_std": std,
        "pixel_min": int(np.flatnonzero(hist)[0]),
        "pixel_max": int(np.flatnonzero(hist)[-1]),
        "pixel_median": q50,
        "pixel_iqr": float(q75 - q25),
        "pixel_q05": q05,
        "pixel_q95": q95,
        "frac_zero": float(hist[0] / total_px),
        "frac_255": float(hist[255] / total_px),
        "per_img_mean_avg": float(img_means.mean()),
        "per_img_mean_std": float(img_means.std()),
        "per_img_std_avg": float(img_stds.mean()),
        "per_img_std_std": float(img_stds.std()),
    }


def _border_mask(h: int, w: int, margin_frac: float = 0.10) -> np.ndarray:
    m_h = max(1, int(round(h * margin_frac)))
    m_w = max(1, int(round(w * margin_frac)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:m_h, :] = True
    mask[-m_h:, :] = True
    mask[:, :m_w] = True
    mask[:, -m_w:] = True
    return mask


def _chunked_img_mean_std(imgs_u8: np.ndarray, chunk_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    n = imgs_u8.shape[0]
    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        chunk = imgs_u8[i0:i1].astype(np.float32)
        means[i0:i1] = chunk.mean(axis=(1, 2))
        stds[i0:i1] = chunk.std(axis=(1, 2))
    return means, stds


def _per_image_border_stats(imgs_u8: np.ndarray, margin_frac: float = 0.10) -> Tuple[np.ndarray, np.ndarray]:
    n, h, w = imgs_u8.shape
    mask = _border_mask(h, w, margin_frac=margin_frac)
    b_mean = np.empty(n, dtype=np.float64)
    b_zero = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, 256):
        i1 = min(n, i0 + 256)
        bp = imgs_u8[i0:i1][:, mask].astype(np.float32)
        b_mean[i0:i1] = bp.mean(axis=1)
        b_zero[i0:i1] = np.mean(bp == 0, axis=1)
    return b_mean, b_zero


def _hash_to_uint64(ih: imagehash.ImageHash) -> np.uint64:
    bits = ih.hash.astype(np.uint8).reshape(-1)
    packed = np.packbits(bits)
    return np.frombuffer(packed.tobytes(), dtype=">u8")[0]


def _pairwise_hash_stats(
    hashes_u64: np.ndarray,
    splits: np.ndarray,
    labels: np.ndarray,
    thresholds: Tuple[int, ...] = (0, 2, 4, 6),
    chunk_size: int = 256,
) -> Dict[str, Any]:
    n = len(hashes_u64)
    bytes_view = hashes_u64.view(np.uint8).reshape(n, 8)
    split_names = ("train", "val", "test")

    pair_counts: Dict[int, Dict[str, int]] = {
        t: {
            "total_pairs": 0,
            "train-train": 0,
            "val-val": 0,
            "test-test": 0,
            "train-val": 0,
            "train-test": 0,
            "val-test": 0,
            "label_mismatch_pairs": 0,
        }
        for t in thresholds
    }
    involved_nodes: Dict[int, Dict[str, set]] = {
        t: {"val_from_train": set(), "test_from_train": set(), "test_from_val": set()}
        for t in thresholds
    }

    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        xor = bytes_view[i0:i1, None, :] ^ bytes_view[None, :, :]
        dists = POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)
        for local_r in range(i1 - i0):
            r = i0 + local_r
            row_d = dists[local_r, r + 1 :]
            if row_d.size == 0:
                continue
            max_t = max(thresholds)
            cand_offsets = np.flatnonzero(row_d <= max_t)
            for off in cand_offsets:
                c = r + 1 + int(off)
                d = int(row_d[off])
                sa, sb = str(splits[r]), str(splits[c])
                la, lb = int(labels[r]), int(labels[c])
                pair_key = (
                    f"{sa}-{sb}"
                    if split_names.index(sa) <= split_names.index(sb)
                    else f"{sb}-{sa}"
                )
                for t in thresholds:
                    if d <= t:
                        pair_counts[t]["total_pairs"] += 1
                        pair_counts[t][pair_key] += 1
                        if la != lb:
                            pair_counts[t]["label_mismatch_pairs"] += 1
                        if pair_key == "train-val":
                            involved_nodes[t]["val_from_train"].add(c if sb == "val" else r)
                        elif pair_key == "train-test":
                            involved_nodes[t]["test_from_train"].add(c if sb == "test" else r)
                        elif pair_key == "val-test":
                            involved_nodes[t]["test_from_val"].add(c if sb == "test" else r)

    out: Dict[str, Any] = {}
    for t in thresholds:
        out[f"d_le_{t}"] = {
            **pair_counts[t],
            "val_images_matching_train": len(involved_nodes[t]["val_from_train"]),
            "test_images_matching_train": len(involved_nodes[t]["test_from_train"]),
            "test_images_matching_val": len(involved_nodes[t]["test_from_val"]),
        }
    return out


def _extract_global_intensity_features(imgs_u8: np.ndarray) -> np.ndarray:
    n = imgs_u8.shape[0]
    feats = np.empty((n, 13), dtype=np.float64)
    for i0 in range(0, n, 512):
        i1 = min(n, i0 + 512)
        chunk_u8 = imgs_u8[i0:i1].reshape(i1 - i0, -1)
        arr = chunk_u8.astype(np.float32)
        feats[i0:i1, 0] = arr.mean(axis=1)
        feats[i0:i1, 1] = arr.std(axis=1)
        feats[i0:i1, 2] = arr.min(axis=1)
        feats[i0:i1, 3] = arr.max(axis=1)
        qs = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95], axis=1)
        feats[i0:i1, 4:9] = qs.T
        feats[i0:i1, 9] = stats.skew(arr, axis=1, bias=False)
        feats[i0:i1, 10] = stats.kurtosis(arr, axis=1, bias=False)
        feats[i0:i1, 11] = np.mean(chunk_u8 == 0, axis=1)
        feats[i0:i1, 12] = np.mean(chunk_u8 == 255, axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_border_only_features(imgs_u8: np.ndarray, margin_frac: float = 0.10) -> np.ndarray:
    """Extract features strictly from the outer frame; interior is completely zeroed/excluded."""
    n, h, w = imgs_u8.shape
    m_h = max(1, int(round(h * margin_frac)))
    m_w = max(1, int(round(w * margin_frac)))

    mask = _border_mask(h, w, margin_frac=margin_frac)
    ds_mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (32, 32), resample=Image.Resampling.NEAREST
    )
    ds_keep = np.asarray(ds_mask_img) > 0
    n_grid = int(ds_keep.sum())

    grid_feats = np.empty((n, n_grid), dtype=np.float64)
    summary = np.empty((n, 15), dtype=np.float64)
    buf = np.zeros((h, w), dtype=np.uint8)

    for i in range(n):
        buf.fill(0)
        buf[mask] = imgs_u8[i][mask]
        im = Image.fromarray(buf, mode="L").resize((32, 32), resample=Image.Resampling.BILINEAR)
        grid_feats[i] = np.asarray(im, dtype=np.float32)[ds_keep] / 255.0

        all_b = imgs_u8[i][mask].astype(np.float32)
        top = imgs_u8[i, :m_h, :].reshape(-1).astype(np.float32)
        bot = imgs_u8[i, -m_h:, :].reshape(-1).astype(np.float32)
        left = imgs_u8[i, :, :m_w].reshape(-1).astype(np.float32)
        right = imgs_u8[i, :, -m_w:].reshape(-1).astype(np.float32)
        summary[i] = [
            all_b.mean(), all_b.std(), np.mean(all_b == 0),
            top.mean(), top.std(), np.mean(top == 0),
            bot.mean(), bot.std(), np.mean(bot == 0),
            left.mean(), left.std(), np.mean(left == 0),
            right.mean(), right.std(), np.mean(right == 0),
        ]

    return np.hstack([summary, grid_feats])


def _eval_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    classes: List[str],
    clf,
) -> Dict[str, Any]:
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    per_cls = f1_score(y_val, preds, labels=list(range(len(classes))), average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
        "accuracy": float(accuracy_score(y_val, preds)),
        "per_class_f1": {cls: float(per_cls[i]) for i, cls in enumerate(classes)},
    }


def _aggregate_seed_probes(seed_runs: List[Dict[str, Any]], classes: List[str]) -> Dict[str, Any]:
    macro_vals = [r["macro_f1"] for r in seed_runs]
    bal_vals = [r["balanced_accuracy"] for r in seed_runs]
    acc_vals = [r["accuracy"] for r in seed_runs]
    per_cls_agg = {}
    for cls in classes:
        vals = [r["per_class_f1"][cls] for r in seed_runs]
        per_cls_agg[cls] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
    return {
        "macro_f1_mean": float(np.mean(macro_vals)),
        "macro_f1_std": float(np.std(macro_vals, ddof=0)),
        "balanced_accuracy_mean": float(np.mean(bal_vals)),
        "balanced_accuracy_std": float(np.std(bal_vals, ddof=0)),
        "accuracy_mean": float(np.mean(acc_vals)),
        "accuracy_std": float(np.std(acc_vals, ddof=0)),
        "per_class_f1": per_cls_agg,
        "per_seed": seed_runs,
    }


def _plot_sample_grid(
    train_imgs: np.ndarray,
    train_labels: np.ndarray,
    classes: List[str],
    out_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(classes), 6, figsize=(12, 6.2))
    for r, cls in enumerate(classes):
        idx = np.flatnonzero(train_labels == r)
        chosen = rng.choice(idx, size=6, replace=False)
        for c, sample_idx in enumerate(chosen):
            ax = axes[r, c]
            ax.imshow(train_imgs[sample_idx], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls, fontsize=11, fontweight="bold")
            ax.set_title(f"idx={int(sample_idx)}", fontsize=8)
    fig.suptitle("MedIMeta Pediatric Pneumonia (Train Split) — Random Samples by Class (seed=42)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_intensity_histograms(
    train_imgs: np.ndarray,
    train_labels: np.ndarray,
    classes: List[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = ["#2b5c8f", "#c44e52", "#4c9f70"]
    bins = np.arange(257)
    centers = np.arange(256)

    for cls_id, cls in enumerate(classes):
        sub = train_imgs[train_labels == cls_id]
        hist = np.zeros(256, dtype=np.float64)
        for i0 in range(0, len(sub), 512):
            hist += np.bincount(sub[i0 : i0 + 512].reshape(-1), minlength=256)
        density = hist / hist.sum()
        axes[0].plot(centers, density, label=cls, color=colors[cls_id], linewidth=1.6)
        sub_means, sub_stds = _chunked_img_mean_std(sub, chunk_size=256)
        axes[1].hist(
            sub_means,
            bins=25,
            alpha=0.45,
            density=True,
            label=cls,
            color=colors[cls_id],
        )
        axes[2].hist(
            sub_stds,
            bins=25,
            alpha=0.45,
            density=True,
            label=cls,
            color=colors[cls_id],
        )

    axes[0].set_title("Pixel Intensity Distribution (Train)")
    axes[0].set_xlabel("Pixel Value (0-255)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].set_title("Per-Image Mean Intensity (Train)")
    axes[1].set_xlabel("Mean Pixel Value")
    axes[1].legend()

    axes[2].set_title("Per-Image Std Intensity (Train)")
    axes[2].set_xlabel("Std Pixel Value")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_class_balance(
    split_stats: Dict[str, Any],
    subset_25_counts: Dict[str, int],
    classes: List[str],
    out_path: Path,
) -> None:
    groups = ["train (100%)", "train (25%, s42)", "val", "test"]
    total_25 = sum(subset_25_counts.values())
    props_by_group = {
        "train (100%)": [split_stats["train"]["proportions"][c] * 100 for c in classes],
        "train (25%, s42)": [subset_25_counts[c] / total_25 * 100 for c in classes],
        "val": [split_stats["val"]["proportions"][c] * 100 for c in classes],
        "test": [split_stats["test"]["proportions"][c] * 100 for c in classes],
    }

    x = np.arange(len(classes))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, grp in enumerate(groups):
        ax.bar(x + (i - 1.5) * width, props_by_group[grp], width=width, label=grp)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Percentage of Split (%)")
    ax.set_title("Class Proportions Across MedIMeta Splits and 25% Subset")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_aspect_ratios(
    df_train: pd.DataFrame,
    classes: List[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    data_ratio = [df_train.loc[df_train["disease class"] == c, "original_image_ratio"].values for c in classes]
    axes[0].boxplot(data_ratio, tick_labels=classes, showfliers=False)
    axes[0].set_title("Original Image Aspect Ratio (W/H) by Class (Train)")
    axes[0].set_ylabel("Aspect Ratio (Width / Height)")
    axes[0].grid(axis="y", alpha=0.3)

    colors = ["#2b5c8f", "#c44e52", "#4c9f70"]
    for i, c in enumerate(classes):
        sub = df_train[df_train["disease class"] == c]
        axes[1].scatter(sub["orig_w"], sub["orig_h"], s=8, alpha=0.35, label=c, color=colors[i])
    axes[1].set_title("Original Image Dimensions by Class (Train)")
    axes[1].set_xlabel("Original Width (px)")
    axes[1].set_ylabel("Original Height (px)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_train_val_duplicates(
    all_imgs_u8: np.ndarray,
    df: pd.DataFrame,
    pairs: List[Tuple[int, int, str]],
    out_path: Path,
) -> bool:
    if not pairs:
        return False
    shown = pairs[:8]
    fig, axes = plt.subplots(len(shown), 2, figsize=(6.2, 2.5 * len(shown)))
    if len(shown) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r, (idx_a, idx_b, desc) in enumerate(shown):
        for c, idx in enumerate((idx_a, idx_b)):
            ax = axes[r, c]
            ax.imshow(all_imgs_u8[idx], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            row = df.iloc[idx]
            ax.set_title(
                f"{row['split']} | {row['disease class']} | pid={row['patient_id']}\n{desc if c == 0 else ''}",
                fontsize=8,
            )
    fig.suptitle("Train vs Val Near/Exact Duplicate Examples (Visual Inspection)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    # 1. Discovery & integrity checks
    with (RAW_DATA_DIR / "info.yaml").open("r", encoding="utf-8") as f:
        info_yaml = yaml.safe_load(f)
    available_datasets = MedIMeta.get_available_datasets(str(MEDIMETA_ROOT))
    available_tasks = MedIMeta.get_available_tasks(str(MEDIMETA_ROOT))
    info_dict = MedIMeta.get_info_dict(str(MEDIMETA_ROOT), DATASET_ID)

    df = pd.read_csv(RAW_DATA_DIR / "annotations.csv")
    sizes = df["original_image_size"].apply(_parse_size_tuple)
    df["orig_w"] = [s[0] for s in sizes]
    df["orig_h"] = [s[1] for s in sizes]
    df["orig_prefix"] = df["original_filepath"].astype(str).apply(lambda p: p.split("/")[-1].split("-")[0])

    with h5py.File(RAW_DATA_DIR / "images.hdf5", "r") as hf:
        hdf5_keys = list(hf.keys())
        hdf5_shape = list(hf["images"].shape)
        hdf5_dtype = str(hf["images"].dtype)
        hdf5_imgs = hf["images"][:]

    # Verify HDF5 matches annotations row order & TIFF files
    tiff_count = len(list((RAW_DATA_DIR / "images").glob("*.tiff")))
    assert len(df) == hdf5_imgs.shape[0] == tiff_count == int(info_yaml["total_num_samples"])

    # Verify MedIMeta loader splits against annotations.csv & split txt files
    split_tensors: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    classes: List[str] = []
    for sp in ("train", "val", "test"):
        imgs_t, lbls_np, cls_list = load_split_tensors(
            MEDIMETA_ROOT, split=sp, task_name=TASK_NAME, dataset_id=DATASET_ID
        )
        imgs_np = imgs_t.squeeze(1).numpy()
        split_tensors[sp] = (imgs_np, lbls_np, cls_list)
        classes = cls_list

        # Check exact alignment with annotations.csv filtered by split
        sub_df = df[df["split"] == sp].reset_index(drop=True)
        assert len(sub_df) == len(lbls_np)
        assert np.array_equal(sub_df["tasks/disease class"].to_numpy(dtype=np.int64), lbls_np)
        expected_indices = [int(Path(fp).stem) for fp in sub_df["filepath"]]
        assert np.array_equal(hdf5_imgs[expected_indices], imgs_np), f"HDF5 mismatch on split={sp}"

    orig_split_counts = {}
    for osp in ("train", "test"):
        _, o_lbls, _ = load_split_tensors(
            MEDIMETA_ROOT, original_split=osp, task_name=TASK_NAME, dataset_id=DATASET_ID
        )
        orig_split_counts[osp] = _compute_class_counts(o_lbls, classes)

    # 2. Class counts, balance, chi-square tests
    split_stats = {sp: _compute_class_counts(split_tensors[sp][1], classes) for sp in ("train", "val", "test")}
    chi2_tests = {
        "train_vs_val": _chi2_between_splits(
            [split_stats["train"]["counts"][c] for c in classes],
            [split_stats["val"]["counts"][c] for c in classes],
        ),
        "train_vs_test": _chi2_between_splits(
            [split_stats["train"]["counts"][c] for c in classes],
            [split_stats["test"]["counts"][c] for c in classes],
        ),
        "val_vs_test": _chi2_between_splits(
            [split_stats["val"]["counts"][c] for c in classes],
            [split_stats["test"]["counts"][c] for c in classes],
        ),
    }

    # 3. Stratified nested subsets for seeds 42, 123, 2026
    train_imgs, train_labels, _ = split_tensors["train"]
    val_imgs, val_labels, _ = split_tensors["val"]
    test_imgs, test_labels, _ = split_tensors["test"]

    subset_summary: Dict[str, Any] = {"seeds": list(SEEDS), "per_seed": {}}
    seed_25_indices: Dict[int, np.ndarray] = {}
    for s in SEEDS:
        subs = make_nested_stratified_subsets(train_labels, seed=s)
        seed_25_indices[s] = subs[0.25]
        per_frac = {}
        for frac, idx in subs.items():
            per_frac[f"{frac:.2f}"] = _compute_class_counts(train_labels[idx], classes)
        subset_summary["per_seed"][str(s)] = per_frac

    subset_summary["jaccard_25pct_overlap"] = {
        "42_vs_123": _jaccard(seed_25_indices[42], seed_25_indices[123]),
        "42_vs_2026": _jaccard(seed_25_indices[42], seed_25_indices[2026]),
        "123_vs_2026": _jaccard(seed_25_indices[123], seed_25_indices[2026]),
    }

    # 4. Image properties & intensity statistics
    intensity_by_split: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        imgs_sp, lbls_sp, _ = split_tensors[sp]
        per_cls = {}
        for cls_id, cls in enumerate(classes):
            per_cls[cls] = _pixel_stats_for_subset(imgs_sp[lbls_sp == cls_id])
        intensity_by_split[sp] = {
            "overall": _pixel_stats_for_subset(imgs_sp),
            "by_class": per_cls,
        }

    # Kruskal-Wallis across classes on train
    train_means, train_stds = _chunked_img_mean_std(train_imgs, chunk_size=256)
    train_border_mean, train_border_zero = _per_image_border_stats(train_imgs, margin_frac=0.10)
    df_train = df[df["split"] == "train"].reset_index(drop=True)

    kw_tests = {}
    for metric_name, vec in [
        ("per_image_mean", train_means),
        ("per_image_std", train_stds),
        ("border_10pct_mean", train_border_mean),
        ("border_10pct_frac_zero", train_border_zero),
        ("original_image_ratio", df_train["original_image_ratio"].to_numpy(dtype=np.float64)),
        ("original_width", df_train["orig_w"].to_numpy(dtype=np.float64)),
        ("original_height", df_train["orig_h"].to_numpy(dtype=np.float64)),
    ]:
        groups = [vec[train_labels == cls_id] for cls_id in range(len(classes))]
        h_stat, p_val = stats.kruskal(*groups)
        kw_tests[metric_name] = {
            "H": float(h_stat),
            "p_value": float(p_val),
            "class_medians": {cls: float(np.median(groups[i])) for i, cls in enumerate(classes)},
        }

    # 5. Leakage checks across all 5856 images
    all_splits_arr = df["split"].to_numpy(dtype=str)
    all_labels_arr = df["tasks/disease class"].to_numpy(dtype=np.int64)

    # 5a. Exact SHA-256 duplicates
    sha_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i in range(len(hdf5_imgs)):
        h = hashlib.sha256(hdf5_imgs[i].tobytes()).hexdigest()
        sha_to_indices[h].append(i)

    dup_groups = [idxs for idxs in sha_to_indices.values() if len(idxs) > 1]
    exact_pair_counts = {
        "train-train": 0,
        "val-val": 0,
        "test-test": 0,
        "train-val": 0,
        "train-test": 0,
        "val-test": 0,
        "label_mismatch_pairs": 0,
    }
    split_order = ("train", "val", "test")
    tv_exact_pairs: List[Tuple[int, int, str]] = []
    exact_val_from_train = set()
    exact_test_from_train = set()
    exact_test_from_val = set()
    for g in dup_groups:
        for a_i in range(len(g)):
            for b_i in range(a_i + 1, len(g)):
                ia, ib = g[a_i], g[b_i]
                sa, sb = str(all_splits_arr[ia]), str(all_splits_arr[ib])
                pk = f"{sa}-{sb}" if split_order.index(sa) <= split_order.index(sb) else f"{sb}-{sa}"
                exact_pair_counts[pk] += 1
                if int(all_labels_arr[ia]) != int(all_labels_arr[ib]):
                    exact_pair_counts["label_mismatch_pairs"] += 1
                if pk == "train-val":
                    exact_val_from_train.add(ib if sb == "val" else ia)
                    tv_exact_pairs.append((ia, ib, "exact SHA-256"))
                elif pk == "train-test":
                    exact_test_from_train.add(ib if sb == "test" else ia)
                elif pk == "val-test":
                    exact_test_from_val.add(ib if sb == "test" else ia)

    exact_dup_summary = {
        "duplicate_groups": len(dup_groups),
        "total_images_in_duplicate_groups": int(sum(len(g) for g in dup_groups)),
        "total_duplicate_pairs": int(sum(len(g) * (len(g) - 1) // 2 for g in dup_groups)),
        "pair_counts": exact_pair_counts,
        "val_images_exact_match_train": len(exact_val_from_train),
        "test_images_exact_match_train": len(exact_test_from_train),
        "test_images_exact_match_val": len(exact_test_from_val),
    }

    # 5b. Perceptual hashes (pHash and dHash)
    phash_u64 = np.empty(len(hdf5_imgs), dtype=np.uint64)
    dhash_u64 = np.empty(len(hdf5_imgs), dtype=np.uint64)
    for i in range(len(hdf5_imgs)):
        pil_im = Image.fromarray(hdf5_imgs[i], mode="L")
        phash_u64[i] = _hash_to_uint64(imagehash.phash(pil_im, hash_size=8))
        dhash_u64[i] = _hash_to_uint64(imagehash.dhash(pil_im, hash_size=8))

    phash_stats = _pairwise_hash_stats(phash_u64, all_splits_arr, all_labels_arr)
    dhash_stats = _pairwise_hash_stats(dhash_u64, all_splits_arr, all_labels_arr)

    # Collect top train-val near-duplicates (pHash d<=4) for visual inspection (never test)
    tv_near_pairs: List[Tuple[int, int, str]] = list(tv_exact_pairs)
    if len(tv_near_pairs) < 8:
        train_idx_all = np.flatnonzero(all_splits_arr == "train")
        val_idx_all = np.flatnonzero(all_splits_arr == "val")
        t_bytes = phash_u64[train_idx_all].view(np.uint8).reshape(len(train_idx_all), 8)
        v_bytes = phash_u64[val_idx_all].view(np.uint8).reshape(len(val_idx_all), 8)
        xor_tv = v_bytes[:, None, :] ^ t_bytes[None, :, :]
        dists_tv = POPCOUNT_LUT[xor_tv].sum(axis=2, dtype=np.uint8)
        v_pos, t_pos = np.where(dists_tv <= 4)
        for vp, tp in zip(v_pos.tolist(), t_pos.tolist()):
            ia, ib = int(train_idx_all[tp]), int(val_idx_all[vp])
            d_val = int(dists_tv[vp, tp])
            tv_near_pairs.append((ia, ib, f"pHash d={d_val}"))
            if len(tv_near_pairs) >= 8:
                break

    # 5c. Patient ID analysis & split vs original_split comparison
    patient_by_split: Dict[str, Any] = {}
    pid_sets: Dict[str, set] = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        vc = sub["patient_id"].value_counts()
        pid_sets[sp] = set(sub["patient_id"].tolist())
        patient_by_split[sp] = {
            "n_images": int(len(sub)),
            "unique_patients": int(len(vc)),
            "imgs_per_patient_min": int(vc.min()),
            "imgs_per_patient_median": float(vc.median()),
            "imgs_per_patient_mean": float(vc.mean()),
            "imgs_per_patient_max": int(vc.max()),
            "patients_with_gt1_image": int((vc > 1).sum()),
        }

    orig_pid_sets = {
        osp: set(df.loc[df["original_split"] == osp, "patient_id"].tolist())
        for osp in ("train", "test")
    }

    # Check multi-label patients across whole dataset and within each split
    pid_n_classes = df.groupby("patient_id")["disease class"].nunique()
    multi_class_pids = pid_n_classes[pid_n_classes > 1].index.tolist()
    pid_n_prefixes = df.groupby("patient_id")["orig_prefix"].nunique()
    multi_prefix_pids = pid_n_prefixes[pid_n_prefixes > 1].index.tolist()

    def _overlap_detail(sp_a: str, sp_b: str, split_col: str = "split") -> Dict[str, Any]:
        sub_a = df[df[split_col] == sp_a]
        sub_b = df[df[split_col] == sp_b]
        shared = set(sub_a["patient_id"]) & set(sub_b["patient_id"])
        shared_same_class = 0
        shared_diff_class = 0
        for pid in shared:
            ca = set(sub_a.loc[sub_a["patient_id"] == pid, "disease class"])
            cb = set(sub_b.loc[sub_b["patient_id"] == pid, "disease class"])
            if ca & cb:
                shared_same_class += 1
            else:
                shared_diff_class += 1
        return {
            "shared_patient_ids": len(shared),
            "shared_with_same_class": shared_same_class,
            "shared_with_disjoint_class_collision": shared_diff_class,
            f"{sp_a}_images_of_shared_patients": int(sub_a["patient_id"].isin(shared).sum()),
            f"{sp_b}_images_of_shared_patients": int(sub_b["patient_id"].isin(shared).sum()),
            f"{sp_b}_images_of_same_class_shared_patients": int(
                sub_b[
                    sub_b["patient_id"].isin(
                        [
                            pid
                            for pid in shared
                            if set(sub_a.loc[sub_a["patient_id"] == pid, "disease class"])
                            & set(sub_b.loc[sub_b["patient_id"] == pid, "disease class"])
                        ]
                    )
                ].shape[0]
            ),
        }

    split_vs_orig_crosstab = {
        f"{k[0]}__{k[1]}": int(v)
        for k, v in df.groupby(["split", "original_split"]).size().to_dict().items()
    }

    patient_leakage = {
        "total_rows": int(len(df)),
        "total_unique_patient_ids": int(df["patient_id"].nunique()),
        "patient_id_dtype": str(df["patient_id"].dtype),
        "patient_id_nulls": int(df["patient_id"].isna().sum()),
        "patients_spanning_multiple_classes": int(len(multi_class_pids)),
        "patients_spanning_multiple_filename_prefixes": int(len(multi_prefix_pids)),
        "by_medimeta_split": patient_by_split,
        "medimeta_split_overlap": {
            "train_val": _overlap_detail("train", "val", "split"),
            "train_test": _overlap_detail("train", "test", "split"),
            "val_test": _overlap_detail("val", "test", "split"),
        },
        "original_split_overlap": {
            "train_test": _overlap_detail("train", "test", "original_split"),
        },
        "split_vs_original_split_crosstab": split_vs_orig_crosstab,
    }

    # 6. Shortcut probes (fit ONLY on train / train-25%, evaluate ONLY on val)
    X_int_tr = _extract_global_intensity_features(train_imgs)
    X_int_val = _extract_global_intensity_features(val_imgs)

    X_brd_tr = _extract_border_only_features(train_imgs, margin_frac=0.10)
    X_brd_val = _extract_border_only_features(val_imgs, margin_frac=0.10)

    df_val = df[df["split"] == "val"].reset_index(drop=True)
    X_meta_tr = df_train[["original_image_ratio", "orig_w", "orig_h"]].to_numpy(dtype=np.float64)
    X_meta_val = df_val[["original_image_ratio", "orig_w", "orig_h"]].to_numpy(dtype=np.float64)

    probe_specs = {
        "dummy_majority": lambda: DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": lambda: DummyClassifier(strategy="stratified", random_state=42),
        "global_intensity_logreg_default": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        "global_intensity_logreg_balanced": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
        "border_only_logreg_default": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, random_state=42)
        ),
        "border_only_logreg_balanced": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        ),
        "metadata_aspect_size_logreg_balanced": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
    }

    feature_lookup = {
        "dummy_majority": (X_int_tr, X_int_val),
        "dummy_stratified": (X_int_tr, X_int_val),
        "global_intensity_logreg_default": (X_int_tr, X_int_val),
        "global_intensity_logreg_balanced": (X_int_tr, X_int_val),
        "border_only_logreg_default": (X_brd_tr, X_brd_val),
        "border_only_logreg_balanced": (X_brd_tr, X_brd_val),
        "metadata_aspect_size_logreg_balanced": (X_meta_tr, X_meta_val),
    }

    probes_100: Dict[str, Any] = {}
    probes_25: Dict[str, Any] = {}
    for pname, clf_fn in probe_specs.items():
        X_tr, X_va = feature_lookup[pname]
        probes_100[pname] = _eval_probe(X_tr, train_labels, X_va, val_labels, classes, clf_fn())
        seed_runs = []
        for s in SEEDS:
            idx_25 = seed_25_indices[s]
            res_s = _eval_probe(X_tr[idx_25], train_labels[idx_25], X_va, val_labels, classes, clf_fn())
            res_s["seed"] = s
            seed_runs.append(res_s)
        probes_25[pname] = _aggregate_seed_probes(seed_runs, classes)

    shortcut_probes = {
        "chance_uniform_macro_f1": float(1.0 / len(classes)),
        "eval_split": "val",
        "border_margin_fraction": 0.10,
        "border_feature_dim": int(X_brd_tr.shape[1]),
        "global_intensity_feature_dim": int(X_int_tr.shape[1]),
        "train_100pct": probes_100,
        "train_25pct_3seeds": probes_25,
    }

    # 7. Figures (train/val only, never test images)
    _plot_sample_grid(train_imgs, train_labels, classes, FIGS_DIR / "sample_grid_per_class.png")
    _plot_intensity_histograms(train_imgs, train_labels, classes, FIGS_DIR / "intensity_histograms_by_class.png")
    _plot_class_balance(
        split_stats,
        subset_summary["per_seed"]["42"]["0.25"]["counts"],
        classes,
        FIGS_DIR / "class_balance_by_split.png",
    )
    _plot_aspect_ratios(df_train, classes, FIGS_DIR / "original_aspect_ratio_by_class.png")
    dup_fig_saved = _plot_train_val_duplicates(
        hdf5_imgs, df, tv_near_pairs, FIGS_DIR / "train_val_near_duplicates.png"
    )

    # 8. Save JSON
    audit_payload: Dict[str, Any] = {
        "generated_at": timestamp,
        "dataset_id": DATASET_ID,
        "task_name": TASK_NAME,
        "classes": classes,
        "discovery_integrity": {
            "available_datasets": available_datasets,
            "available_tasks": available_tasks,
            "info_yaml_total_samples": int(info_yaml["total_num_samples"]),
            "info_yaml_input_size": list(info_yaml["input_size"]),
            "info_yaml_splits": dict(info_yaml["splits_num_samples"]),
            "info_yaml_original_splits": dict(info_yaml["original_splits_num_samples"]),
            "info_dict_splits": dict(info_dict["splits_num_samples"]),
            "tiff_count": tiff_count,
            "hdf5_keys": hdf5_keys,
            "hdf5_images_shape": hdf5_shape,
            "hdf5_images_dtype": hdf5_dtype,
            "annotations_rows": int(len(df)),
        },
        "split_class_balance": split_stats,
        "original_split_class_balance": orig_split_counts,
        "split_distribution_chi2": chi2_tests,
        "nested_subsets": subset_summary,
        "image_intensity_stats": intensity_by_split,
        "train_class_kruskal_wallis": kw_tests,
        "exact_duplicates_sha256": exact_dup_summary,
        "near_duplicates_phash": phash_stats,
        "near_duplicates_dhash": dhash_stats,
        "patient_leakage": patient_leakage,
        "shortcut_probes": shortcut_probes,
        "figures": {
            "sample_grid_per_class": "reports/figs/sample_grid_per_class.png",
            "intensity_histograms_by_class": "reports/figs/intensity_histograms_by_class.png",
            "class_balance_by_split": "reports/figs/class_balance_by_split.png",
            "original_aspect_ratio_by_class": "reports/figs/original_aspect_ratio_by_class.png",
            "train_val_near_duplicates": "reports/figs/train_val_near_duplicates.png" if dup_fig_saved else None,
        },
    }

    RESULTS_JSON.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # 9. Render script-generated Markdown report
    def fmt_pct(x: float) -> str:
        return f"{100.0 * x:.2f}%"

    md: List[str] = [
        "# Phase 1 Dataset Audit (`reports/data_audit.md`)",
        "",
        f"- **Generated at:** `{timestamp}`",
        f"- **Script:** `scripts/audit.py`",
        f"- **Backing JSON artifact:** `results/data_audit.json`",
        "",
        "## 1. Discovery & File Integrity",
        "",
        f"- **Dataset ID:** `{DATASET_ID}` | **Task name:** `{TASK_NAME}` | **Classes (order 0, 1, 2):** `{classes}`",
        f"- **`MedIMeta.get_available_datasets('data_medimeta')`:** `{available_datasets}`",
        f"- **`MedIMeta.get_available_tasks('data_medimeta')`:** `{available_tasks}`",
        f"- **Sample count cross-check:** `info.yaml={info_yaml['total_num_samples']}`, `annotations.csv={len(df)}`, `images/*.tiff={tiff_count}`, `images.hdf5={hdf5_shape}` (`{hdf5_dtype}`). All match exactly.",
        f"- **Split counts (`split=`):** `train={split_stats['train']['total']}`, `val={split_stats['val']['total']}`, `test={split_stats['test']['total']}` (sum={split_stats['train']['total'] + split_stats['val']['total'] + split_stats['test']['total']}).",
        f"- **Original split counts (`original_split=`):** `train={orig_split_counts['train']['total']}`, `test={orig_split_counts['test']['total']}`, `val=0`.",
        "",
        "## 2. Class Balance per Split & Distribution Shift Tests",
        "",
        "| Split | Total | NORMAL (0) | BACTERIA (1) | VIRUS (2) | Max/Min Ratio |",
        "|-------|------:|-----------:|-------------:|----------:|--------------:|",
    ]
    for label_sp, stats_obj in [
        ("`train` (MedIMeta)", split_stats["train"]),
        ("`val` (MedIMeta)", split_stats["val"]),
        ("`test` (MedIMeta)", split_stats["test"]),
        ("`original_split=train`", orig_split_counts["train"]),
        ("`original_split=test`", orig_split_counts["test"]),
    ]:
        c = stats_obj["counts"]
        p = stats_obj["proportions"]
        md.append(
            f"| {label_sp} | {stats_obj['total']} | "
            f"{c['NORMAL']} ({fmt_pct(p['NORMAL'])}) | "
            f"{c['BACTERIA']} ({fmt_pct(p['BACTERIA'])}) | "
            f"{c['VIRUS']} ({fmt_pct(p['VIRUS'])}) | "
            f"{stats_obj['imbalance_ratio_max_min']:.2f}x |"
        )

    md.extend(
        [
            "",
            "### Split Distribution Chi-Square Tests (df=2)",
            "",
            "| Comparison | Pearson $\\chi^2$ | p-value | Cramér's V |",
            "|------------|------------------:|--------:|-----------:|",
        ]
    )
    for k, label in [("train_vs_val", "`train` vs `val`"), ("train_vs_test", "`train` vs `test`"), ("val_vs_test", "`val` vs `test`")]:
        t = chi2_tests[k]
        md.append(f"| {label} | {t['chi2']:.4f} | {t['p_value']:.4e} | {t['cramers_v']:.4f} |")

    md.extend(
        [
            "",
            "### Stratified Nested Subsets (Seeds 42, 123, 2026 — Identical Counts Across Seeds)",
            "",
            "| Fraction | Total | NORMAL (0) | BACTERIA (1) | VIRUS (2) |",
            "|----------|------:|-----------:|-------------:|----------:|",
        ]
    )
    s42 = subset_summary["per_seed"]["42"]
    for frac_key in ("0.10", "0.25", "0.50", "1.00"):
        row = s42[frac_key]
        c = row["counts"]
        md.append(
            f"| `{float(frac_key)*100:.0f}%` | {row['total']} | {c['NORMAL']} | {c['BACTERIA']} | {c['VIRUS']} |"
        )
    jacc = subset_summary["jaccard_25pct_overlap"]
    md.append(
        f"\n- **25% subset pairwise Jaccard overlap across seeds:** `42 vs 123 = {jacc['42_vs_123']:.4f}`, "
        f"`42 vs 2026 = {jacc['42_vs_2026']:.4f}`, `123 vs 2026 = {jacc['123_vs_2026']:.4f}`."
    )
    md.append("- Figure: `reports/figs/class_balance_by_split.png`")

    md.extend(
        [
            "",
            "## 3. Image Properties & Class-Wise Intensity Statistics",
            "",
            f"- **Tensor shape per image:** `(1, 224, 224)` (`uint8`, values `[0, 255]`, single-channel grayscale).",
            "",
            "### Train Split Pixel & Metadata Statistics by Class",
            "",
            "| Class | N | Pixel Mean | Pixel Std | Median (IQR) | Frac == 0 | Frac == 255 | Orig Ratio Median |",
            "|-------|--:|-----------:|----------:|-------------:|----------:|------------:|------------------:|",
        ]
    )
    for cls in classes:
        st = intensity_by_split["train"]["by_class"][cls]
        med_ratio = kw_tests["original_image_ratio"]["class_medians"][cls]
        md.append(
            f"| `{cls}` | {st['n_images']} | {st['pixel_mean']:.2f} | {st['pixel_std']:.2f} | "
            f"{st['pixel_median']:.1f} ({st['pixel_iqr']:.1f}) | {fmt_pct(st['frac_zero'])} | "
            f"{fmt_pct(st['frac_255'])} | {med_ratio:.3f} |"
        )

    md.extend(
        [
            "",
            "### Kruskal-Wallis H-Test Across Classes on `train` (df=2)",
            "",
            "| Feature | H-statistic | p-value | NORMAL median | BACTERIA median | VIRUS median |",
            "|---------|------------:|--------:|--------------:|----------------:|-------------:|",
        ]
    )
    for fname, res in kw_tests.items():
        cm = res["class_medians"]
        md.append(
            f"| `{fname}` | {res['H']:.2f} | {res['p_value']:.4e} | "
            f"{cm['NORMAL']:.4f} | {cm['BACTERIA']:.4f} | {cm['VIRUS']:.4f} |"
        )

    md.extend(
        [
            "",
            "- Figures: `reports/figs/sample_grid_per_class.png`, `reports/figs/intensity_histograms_by_class.png`, `reports/figs/original_aspect_ratio_by_class.png`",
            "",
            "## 4. Leakage Checks: Exact Duplicates, Near-Duplicates & Patient Overlap",
            "",
            "### 4.1 Exact Image Duplicates (SHA-256 of Raw `(224, 224)` `uint8` Bytes)",
            "",
            f"- **Duplicate groups:** `{exact_dup_summary['duplicate_groups']}` (`{exact_dup_summary['total_images_in_duplicate_groups']}` images, `{exact_dup_summary['total_duplicate_pairs']}` pairs)",
            f"- **Pair counts:** `train-train={exact_pair_counts['train-train']}`, `val-val={exact_pair_counts['val-val']}`, `test-test={exact_pair_counts['test-test']}`, "
            f"`train-val={exact_pair_counts['train-val']}`, `train-test={exact_pair_counts['train-test']}`, `val-test={exact_pair_counts['val-test']}`",
            f"- **Cross-split images with exact match:** `val` matching `train` = `{exact_dup_summary['val_images_exact_match_train']}`, "
            f"`test` matching `train` = `{exact_dup_summary['test_images_exact_match_train']}`, "
            f"`test` matching `val` = `{exact_dup_summary['test_images_exact_match_val']}`, "
            f"label-mismatch duplicate pairs = `{exact_pair_counts['label_mismatch_pairs']}`.",
            "",
            "### 4.2 Perceptual Hash Near-Duplicates (`imagehash` 64-bit pHash & dHash)",
            "",
            "| Hash | Threshold | Total Pairs | `train-train` | `train-val` | `train-test` | `val-test` | `val` imgs matching `train` | `test` imgs matching `train` | Label Mismatch Pairs |",
            "|------|-----------|------------:|--------------:|------------:|-------------:|-----------:|--------------------------:|---------------------------:|---------------------:|",
        ]
    )
    for hname, hdict in [("pHash", phash_stats), ("dHash", dhash_stats)]:
        for t in (0, 2, 4, 6):
            r = hdict[f"d_le_{t}"]
            md.append(
                f"| {hname} | `d <= {t}` | {r['total_pairs']} | {r['train-train']} | {r['train-val']} | "
                f"{r['train-test']} | {r['val-test']} | {r['val_images_matching_train']} | "
                f"{r['test_images_matching_train']} | {r['label_mismatch_pairs']} |"
            )
    if dup_fig_saved:
        md.append("\n- Visual check (`train` vs `val` only): `reports/figs/train_val_near_duplicates.png`")

    ov_tv = patient_leakage["medimeta_split_overlap"]["train_val"]
    ov_tt = patient_leakage["medimeta_split_overlap"]["train_test"]
    ov_vt = patient_leakage["medimeta_split_overlap"]["val_test"]
    ov_orig = patient_leakage["original_split_overlap"]["train_test"]

    md.extend(
        [
            "",
            "### 4.3 Patient / Subject Identifier Overlap (`annotations.csv` `patient_id`)",
            "",
            f"- **`patient_id` column:** present, `{patient_leakage['patient_id_dtype']}`, `{patient_leakage['patient_id_nulls']}` nulls, `{patient_leakage['total_unique_patient_ids']}` unique values across `{patient_leakage['total_rows']}` images.",
            f"- **IDs spanning multiple disease classes:** `{patient_leakage['patients_spanning_multiple_classes']}`; spanning multiple `original_filepath` prefixes: `{patient_leakage['patients_spanning_multiple_filename_prefixes']}`.",
            "",
            "| Split | Images | Unique `patient_id` | Images/Patient (min / med / mean / max) | Patients >1 img |",
            "|-------|-------:|--------------------:|----------------------------------------:|----------------:|",
        ]
    )
    for sp in ("train", "val", "test"):
        ps = patient_by_split[sp]
        md.append(
            f"| `{sp}` | {ps['n_images']} | {ps['unique_patients']} | "
            f"{ps['imgs_per_patient_min']} / {ps['imgs_per_patient_median']:.1f} / {ps['imgs_per_patient_mean']:.2f} / {ps['imgs_per_patient_max']} | "
            f"{ps['patients_with_gt1_image']} |"
        )

    md.extend(
        [
            "",
            "| Split Pair | Shared `patient_id`s | Same-Class Shared | Disjoint-Class Collisions | Target-Split Images in Shared IDs | Same-Class Target Images |",
            "|------------|---------------------:|------------------:|--------------------------:|----------------------------------:|-------------------------:|",
            f"| `split=train` vs `split=val` | {ov_tv['shared_patient_ids']} | {ov_tv['shared_with_same_class']} | {ov_tv['shared_with_disjoint_class_collision']} | {ov_tv['val_images_of_shared_patients']} / {split_stats['val']['total']} | {ov_tv['val_images_of_same_class_shared_patients']} |",
            f"| `split=train` vs `split=test` | {ov_tt['shared_patient_ids']} | {ov_tt['shared_with_same_class']} | {ov_tt['shared_with_disjoint_class_collision']} | {ov_tt['test_images_of_shared_patients']} / {split_stats['test']['total']} | {ov_tt['test_images_of_same_class_shared_patients']} |",
            f"| `split=val` vs `split=test` | {ov_vt['shared_patient_ids']} | {ov_vt['shared_with_same_class']} | {ov_vt['shared_with_disjoint_class_collision']} | {ov_vt['test_images_of_shared_patients']} / {split_stats['test']['total']} | {ov_vt['test_images_of_same_class_shared_patients']} |",
            f"| `original_split=train` vs `test` | {ov_orig['shared_patient_ids']} | {ov_orig['shared_with_same_class']} | {ov_orig['shared_with_disjoint_class_collision']} | {ov_orig['test_images_of_shared_patients']} / {orig_split_counts['test']['total']} | {ov_orig['test_images_of_same_class_shared_patients']} |",
            "",
            f"- **`split=` vs `original_split=` mapping:** `{split_vs_orig_crosstab}` (`val` of `{split_stats['val']['total']}` images was carved from `original_split=train`; `split=test` is identical to `original_split=test`).",
            "",
            "## 5. Shortcut Probes (Fit on `train` Only, Evaluated on `val` Only)",
            "",
            f"- **Theoretical uniform chance macro-F1 (1/3):** `{shortcut_probes['chance_uniform_macro_f1']:.4f}`",
            f"- **Border frame definition:** outer `10%` (`22 px` on all 4 sides of `224x224`; interior `180x180` zeroed/excluded). Border feature dim=`{shortcut_probes['border_feature_dim']}`; Global intensity dim=`{shortcut_probes['global_intensity_feature_dim']}`.",
            "",
            "| Probe | 100% Train Macro-F1 | 100% Bal-Acc | 25% Train Macro-F1 (mean ± std) | 25% Bal-Acc (mean ± std) |",
            "|-------|--------------------:|-------------:|--------------------------------:|-------------------------:|",
        ]
    )
    for pname in probe_specs:
        r100 = probes_100[pname]
        r25 = probes_25[pname]
        md.append(
            f"| `{pname}` | {r100['macro_f1']:.4f} | {r100['balanced_accuracy']:.4f} | "
            f"{r25['macro_f1_mean']:.4f} ± {r25['macro_f1_std']:.4f} | "
            f"{r25['balanced_accuracy_mean']:.4f} ± {r25['balanced_accuracy_std']:.4f} |"
        )

    md.extend(
        [
            "",
            "## 6. Label Quality & Provenance Notes",
            "",
            "- **Recorded in `data/info.yaml`:** derived from Kermany, Zhang, Goldbaum (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5):1122-1131.e9, Mendeley Data V2 (`10.17632/rscbjbr9sj.2`), packaged in MedIMeta (`10.5281/zenodo.7884735`, CC BY-SA 4.0). `info.yaml` lists `subject_overlaps: []` across *other* MedIMeta datasets (`domain_overlaps: [cxr]`), not within-dataset patient splits.",
            "- **Recorded in `data/annotations.csv`:** preserves `original_filepath` (`train/...` or `test/...`), `patient_id`, `disease class` (`NORMAL`/`BACTERIA`/`VIRUS`), `pneumonia presence`, `original_image_size`, and `original_image_ratio`.",
            "- **Clinical labeling & inter-rater details:** `TBD (needs opening Kermany et al. 2018 and Woerner et al. 2025 in Phase 3 literature review)` — `info.yaml` does not contain inter-rater statistics.",
        ]
    )

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_JSON} and {REPORT_MD}")


if __name__ == "__main__":
    main()
