# Phase 1 Findings: Full Dataset Study & Plan Adjustments

- **Evidence artifacts:** `results/data_audit.json`, `reports/data_audit.md`, `reports/figs/sample_grid_per_class.png`, `reports/figs/intensity_histograms_by_class.png`, `reports/figs/class_balance_by_split.png`, `reports/figs/original_aspect_ratio_by_class.png`, `reports/figs/train_val_near_duplicates.png`.
- **Script:** `scripts/audit.py`. All numbers below come directly from `results/data_audit.json`.

## 1. Split Counts, Class Imbalance & Distribution Shift

| Split | Total | NORMAL (0) | BACTERIA (1) | VIRUS (2) | Max/Min Ratio |
|-------|------:|-----------:|-------------:|----------:|--------------:|
| `train` | 4415 | 1161 (26.30%) | 2107 (47.72%) | 1147 (25.98%) | 1.84x |
| `train` (25% subset) | 1104 | 290 (26.27%) | 527 (47.74%) | 287 (26.00%) | 1.84x |
| `val` | 817 | 188 (23.01%) | 431 (52.75%) | 198 (24.24%) | 2.29x |
| `test` | 624 | 234 (37.50%) | 242 (38.78%) | 148 (23.72%) | 1.64x |

- **Split distribution shift ($\chi^2$, df=2):** `val` vs `test` differs strongly ($\chi^2 = 40.1884$, $p = 1.8758 \times 10^{-9}$, Cramér's $V = 0.1670$); `train` vs `test` also differs ($\chi^2 = 35.2526$, $p = 2.2130 \times 10^{-8}$, $V = 0.0836$); `train` vs `val` differs mildly ($\chi^2 = 7.2992$, $p = 0.0260$, $V = 0.0374$).
- **25% subset independence:** Pairwise Jaccard overlaps across seeds `42`, `123`, `2026` are `0.1260` (`42 vs 123`), `0.1464` (`42 vs 2026`), and `0.1429` (`123 vs 2026`), confirming diverse sampling across the 3 seeds.

## 2. Leakage Audit: Patient IDs, Exact Duplicates & Near-Duplicates

- **Patient IDs (`annotations.csv` `patient_id`):** `3081` unique `int64` IDs across `5856` rows (`0` nulls).
  - **Cross-split overlap (`split=` and `original_split=`):** **`0` shared `patient_id`s** between `train` & `val`, `train` & `test`, `val` & `test`, and `original_split` `train` & `test`.
  - **Numeric ID collision note:** `809` numeric `patient_id` values appear under more than one class/filename prefix *within* the dataset (`patients_spanning_multiple_classes = 809`, `patients_spanning_multiple_filename_prefixes = 809`), indicating numeric IDs are not globally unique across disease prefixes; however, MedIMeta kept every `patient_id` isolated to a single split (`val` was carved from `original_split=train`: `{'train__train': 4415, 'val__train': 817, 'test__test': 624}`).
- **Exact SHA-256 duplicates:** `27` duplicate groups (`56` images, `31` pairs): `26` `train-train`, `2` `val-val`, `3` `test-test`, and **`0` cross-split pairs** (`train-val=0`, `train-test=0`, `val-test=0`, `0` label mismatches).
- **Perceptual near-duplicates:**
  - `pHash d <= 0`: `1` `train-val` pair (`1` `val` image), `0` `train-test`, `0` `val-test`.
  - `pHash d <= 2`: `13` `train-val` pairs (`11` `val` images), `9` `train-test` pairs (`9` `test` images), `4` `val-test` pairs (`4` `test` images).
  - `pHash d <= 4` (`179` `train-val`, `139` `train-test`): visual inspection of `train` vs `val` pairs in `reports/figs/train_val_near_duplicates.png` confirms `d = 4` mostly pairs distinct patients with similar chest framing rather than identical radiographs.

## 3. Image Statistics & Severe Border / Letterbox Shortcut

- **Class-wise intensity & aspect-ratio shift (`train`):**
  - `NORMAL` (`N=1161`): pixel mean `100.80` (std `73.54`), `23.59%` exact-zero pixels, `original_image_ratio` median `1.223` (`1636 x 1322`).
  - `BACTERIA` (`N=2107`): pixel mean `83.28` (std `74.26`), `33.28%` exact-zero pixels, `original_image_ratio` median `1.480` (`1132 x 760`).
  - `VIRUS` (`N=1147`): pixel mean `84.42` (std `78.16`), `36.04%` exact-zero pixels, `original_image_ratio` median `1.506` (`1264 x 824`).
  - Kruskal-Wallis tests across the 3 classes on `train` are strongly significant for `per_image_mean` ($H=671.90$, $p=1.25 \times 10^{-146}$), `border_10pct_mean` ($H=294.75$, $p=9.92 \times 10^{-65}$), and `original_image_ratio` ($H=1388.87$, $p=2.57 \times 10^{-302}$).
- **Visual mechanism (`reports/figs/sample_grid_per_class.png`):** MedIMeta resized rectangular source radiographs to `224x224` using black (`0`) letterbox bars at top and bottom. Wider pneumonia X-rays have larger black borders than `NORMAL` X-rays.
- **Shortcut probes on `val` (fit on `train` only; uniform chance macro-F1 = `0.3333`):**
  - `dummy_majority`: `0.2302` macro-F1 (100% and 25%).
  - `metadata_aspect_size_logreg_balanced`: `0.6066` (100% train), `0.6019 ± 0.0083` (25% train).
  - `global_intensity_logreg_balanced`: `0.6566` (100% train), `0.6502 ± 0.0112` (25% train).
  - `border_only_logreg_default` (outer `22 px` frame only, interior `180x180` zeroed): **`0.6785`** (100% train), **`0.6622 ± 0.0106`** (25% train).

## 4. Resulting Plan Changes (§7 Decision Rules)

Logged in `implementation.md` §7 & §15 and queued for user sign-off in `reports/open_questions.md`:
1. Select checkpoints/hyperparameters strictly by unweighted `macro_f1` on `val` (mitigating `val`'s `52.75%` `BACTERIA` skew vs `test`'s `38.78%`).
2. Keep class-aware methods (E3/E4/E7) and per-class F1 reporting central (`VIRUS` = `287` images at 25%).
3. Make Grad-CAM border-mass quantification mandatory for baseline and proposed models, and propose controlled ablations (border masking / lung crop, non-zero intensity normalization, and `pHash d <= 2` / SHA-256 deduplicated-test side analysis) without altering baseline B-25 or predefined splits.
