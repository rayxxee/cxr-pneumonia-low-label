# Phase 1 Dataset Audit (`reports/data_audit.md`)

- **Generated at:** `2026-12-10T13:32:53+05:00`
- **Script:** `scripts/audit.py`
- **Backing JSON artifact:** `results/data_audit.json`

## 1. Discovery & File Integrity

- **Dataset ID:** `pneumonia` | **Task name:** `disease class` | **Classes (order 0, 1, 2):** `['NORMAL', 'BACTERIA', 'VIRUS']`
- **`MedIMeta.get_available_datasets('data_medimeta')`:** `['pneumonia']`
- **`MedIMeta.get_available_tasks('data_medimeta')`:** `{'pneumonia': ['pneumonia presence', 'disease class']}`
- **Sample count cross-check:** `info.yaml=5856`, `annotations.csv=5856`, `images/*.tiff=5856`, `images.hdf5=[5856, 224, 224]` (`uint8`). All match exactly.
- **Split counts (`split=`):** `train=4415`, `val=817`, `test=624` (sum=5856).
- **Original split counts (`original_split=`):** `train=5232`, `test=624`, `val=0`.

## 2. Class Balance per Split & Distribution Shift Tests

| Split | Total | NORMAL (0) | BACTERIA (1) | VIRUS (2) | Max/Min Ratio |
|-------|------:|-----------:|-------------:|----------:|--------------:|
| `train` (MedIMeta) | 4415 | 1161 (26.30%) | 2107 (47.72%) | 1147 (25.98%) | 1.84x |
| `val` (MedIMeta) | 817 | 188 (23.01%) | 431 (52.75%) | 198 (24.24%) | 2.29x |
| `test` (MedIMeta) | 624 | 234 (37.50%) | 242 (38.78%) | 148 (23.72%) | 1.64x |
| `original_split=train` | 5232 | 1349 (25.78%) | 2538 (48.51%) | 1345 (25.71%) | 1.89x |
| `original_split=test` | 624 | 234 (37.50%) | 242 (38.78%) | 148 (23.72%) | 1.64x |

### Split Distribution Chi-Square Tests (df=2)

| Comparison | Pearson $\chi^2$ | p-value | Cramér's V |
|------------|------------------:|--------:|-----------:|
| `train` vs `val` | 7.2992 | 2.6002e-02 | 0.0374 |
| `train` vs `test` | 35.2526 | 2.2130e-08 | 0.0836 |
| `val` vs `test` | 40.1884 | 1.8758e-09 | 0.1670 |

### Stratified Nested Subsets (Seeds 42, 123, 2026 — Identical Counts Across Seeds)

| Fraction | Total | NORMAL (0) | BACTERIA (1) | VIRUS (2) |
|----------|------:|-----------:|-------------:|----------:|
| `10%` | 442 | 116 | 211 | 115 |
| `25%` | 1104 | 290 | 527 | 287 |
| `50%` | 2208 | 580 | 1054 | 574 |
| `100%` | 4415 | 1161 | 2107 | 1147 |

- **25% subset pairwise Jaccard overlap across seeds:** `42 vs 123 = 0.1260`, `42 vs 2026 = 0.1464`, `123 vs 2026 = 0.1429`.
- Figure: `reports/figs/class_balance_by_split.png`

## 3. Image Properties & Class-Wise Intensity Statistics

- **Tensor shape per image:** `(1, 224, 224)` (`uint8`, values `[0, 255]`, single-channel grayscale).

### Train Split Pixel & Metadata Statistics by Class

| Class | N | Pixel Mean | Pixel Std | Median (IQR) | Frac == 0 | Frac == 255 | Orig Ratio Median |
|-------|--:|-----------:|----------:|-------------:|----------:|------------:|------------------:|
| `NORMAL` | 1161 | 100.80 | 73.54 | 111.0 (153.0) | 23.59% | 0.02% | 1.223 |
| `BACTERIA` | 2107 | 83.28 | 74.26 | 84.0 (154.0) | 33.28% | 0.00% | 1.480 |
| `VIRUS` | 1147 | 84.42 | 78.16 | 85.0 (159.0) | 36.04% | 0.01% | 1.506 |

### Kruskal-Wallis H-Test Across Classes on `train` (df=2)

| Feature | H-statistic | p-value | NORMAL median | BACTERIA median | VIRUS median |
|---------|------------:|--------:|--------------:|----------------:|-------------:|
| `per_image_mean` | 671.90 | 1.2548e-146 | 100.0061 | 81.3467 | 82.2628 |
| `per_image_std` | 213.15 | 5.1854e-47 | 71.7301 | 71.5439 | 75.9416 |
| `border_10pct_mean` | 294.75 | 9.9175e-65 | 26.5240 | 19.2512 | 15.5487 |
| `border_10pct_frac_zero` | 199.01 | 6.0951e-44 | 0.6488 | 0.6486 | 0.7052 |
| `original_image_ratio` | 1388.87 | 2.5709e-302 | 1.2234 | 1.4796 | 1.5060 |
| `original_width` | 1548.01 | 0.0000e+00 | 1636.0000 | 1132.0000 | 1264.0000 |
| `original_height` | 1806.39 | 0.0000e+00 | 1322.0000 | 760.0000 | 824.0000 |

- Figures: `reports/figs/sample_grid_per_class.png`, `reports/figs/intensity_histograms_by_class.png`, `reports/figs/original_aspect_ratio_by_class.png`

## 4. Leakage Checks: Exact Duplicates, Near-Duplicates & Patient Overlap

### 4.1 Exact Image Duplicates (SHA-256 of Raw `(224, 224)` `uint8` Bytes)

- **Duplicate groups:** `27` (`56` images, `31` pairs)
- **Pair counts:** `train-train=26`, `val-val=2`, `test-test=3`, `train-val=0`, `train-test=0`, `val-test=0`
- **Cross-split images with exact match:** `val` matching `train` = `0`, `test` matching `train` = `0`, `test` matching `val` = `0`, label-mismatch duplicate pairs = `0`.

### 4.2 Perceptual Hash Near-Duplicates (`imagehash` 64-bit pHash & dHash)

| Hash | Threshold | Total Pairs | `train-train` | `train-val` | `train-test` | `val-test` | `val` imgs matching `train` | `test` imgs matching `train` | Label Mismatch Pairs |
|------|-----------|------------:|--------------:|------------:|-------------:|-----------:|--------------------------:|---------------------------:|---------------------:|
| pHash | `d <= 0` | 34 | 28 | 1 | 0 | 0 | 1 | 0 | 2 |
| pHash | `d <= 2` | 97 | 62 | 13 | 9 | 4 | 11 | 9 | 25 |
| pHash | `d <= 4` | 922 | 530 | 179 | 139 | 32 | 103 | 76 | 254 |
| pHash | `d <= 6` | 6940 | 3939 | 1405 | 1159 | 208 | 343 | 275 | 2336 |
| dHash | `d <= 0` | 522 | 294 | 107 | 81 | 20 | 54 | 48 | 166 |
| dHash | `d <= 2` | 21727 | 11651 | 4202 | 4300 | 781 | 322 | 276 | 9305 |
| dHash | `d <= 4` | 197106 | 107563 | 38624 | 37500 | 6651 | 597 | 475 | 90968 |
| dHash | `d <= 6` | 784111 | 430712 | 158292 | 142203 | 26350 | 753 | 582 | 378973 |

- Visual check (`train` vs `val` only): `reports/figs/train_val_near_duplicates.png`

### 4.3 Patient / Subject Identifier Overlap (`annotations.csv` `patient_id`)

- **`patient_id` column:** present, `int64`, `0` nulls, `3081` unique values across `5856` images.
- **IDs spanning multiple disease classes:** `809`; spanning multiple `original_filepath` prefixes: `809`.

| Split | Images | Unique `patient_id` | Images/Patient (min / med / mean / max) | Patients >1 img |
|-------|-------:|--------------------:|----------------------------------------:|----------------:|
| `train` | 4415 | 2252 | 1 / 1.0 / 1.96 / 16 | 1067 |
| `val` | 817 | 398 | 1 / 1.0 / 2.05 / 30 | 183 |
| `test` | 624 | 431 | 1 / 1.0 / 1.45 / 9 | 80 |

| Split Pair | Shared `patient_id`s | Same-Class Shared | Disjoint-Class Collisions | Target-Split Images in Shared IDs | Same-Class Target Images |
|------------|---------------------:|------------------:|--------------------------:|----------------------------------:|-------------------------:|
| `split=train` vs `split=val` | 0 | 0 | 0 | 0 / 817 | 0 |
| `split=train` vs `split=test` | 0 | 0 | 0 | 0 / 624 | 0 |
| `split=val` vs `split=test` | 0 | 0 | 0 | 0 / 624 | 0 |
| `original_split=train` vs `test` | 0 | 0 | 0 | 0 / 624 | 0 |

- **`split=` vs `original_split=` mapping:** `{'test__test': 624, 'train__train': 4415, 'val__train': 817}` (`val` of `817` images was carved from `original_split=train`; `split=test` is identical to `original_split=test`).

## 5. Shortcut Probes (Fit on `train` Only, Evaluated on `val` Only)

- **Theoretical uniform chance macro-F1 (1/3):** `0.3333`
- **Border frame definition:** outer `10%` (`22 px` on all 4 sides of `224x224`; interior `180x180` zeroed/excluded). Border feature dim=`363`; Global intensity dim=`13`.

| Probe | 100% Train Macro-F1 | 100% Bal-Acc | 25% Train Macro-F1 (mean ± std) | 25% Bal-Acc (mean ± std) |
|-------|--------------------:|-------------:|--------------------------------:|-------------------------:|
| `dummy_majority` | 0.2302 | 0.3333 | 0.2302 ± 0.0000 | 0.3333 ± 0.0000 |
| `dummy_stratified` | 0.3347 | 0.3363 | 0.3347 ± 0.0000 | 0.3363 ± 0.0000 |
| `global_intensity_logreg_default` | 0.6403 | 0.6475 | 0.6403 ± 0.0125 | 0.6482 ± 0.0085 |
| `global_intensity_logreg_balanced` | 0.6566 | 0.6762 | 0.6502 ± 0.0112 | 0.6687 ± 0.0076 |
| `border_only_logreg_default` | 0.6785 | 0.6748 | 0.6622 ± 0.0106 | 0.6560 ± 0.0108 |
| `border_only_logreg_balanced` | 0.6642 | 0.6738 | 0.6590 ± 0.0064 | 0.6657 ± 0.0058 |
| `metadata_aspect_size_logreg_balanced` | 0.6066 | 0.6391 | 0.6019 ± 0.0083 | 0.6300 ± 0.0028 |

## 6. Label Quality & Provenance Notes

- **Recorded in `data/info.yaml`:** derived from Kermany, Zhang, Goldbaum (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5):1122-1131.e9, Mendeley Data V2 (`10.17632/rscbjbr9sj.2`), packaged in MedIMeta (`10.5281/zenodo.7884735`, CC BY-SA 4.0). `info.yaml` lists `subject_overlaps: []` across *other* MedIMeta datasets (`domain_overlaps: [cxr]`), not within-dataset patient splits.
- **Recorded in `data/annotations.csv`:** preserves `original_filepath` (`train/...` or `test/...`), `patient_id`, `disease class` (`NORMAL`/`BACTERIA`/`VIRUS`), `pneumonia presence`, `original_image_size`, and `original_image_ratio`.
- **Clinical labeling & inter-rater details:** `TBD (needs opening Kermany et al. 2018 and Woerner et al. 2025 in Phase 3 literature review)` — `info.yaml` does not contain inter-rater statistics.
