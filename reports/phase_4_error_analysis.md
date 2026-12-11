# Phase 4 Error Analysis Report (`reports/phase_4_error_analysis.md`)

All metrics, confusion matrices, Grad-CAM border-mass scores, calibration ECE values, and sensitivity checks below come directly from saved `--final` JSONs (`results/final/**/*.json`), `results/summary_tables.json`, and `results/gradcam_border_mass.json`.

---

## 1. Confusion Matrix Analysis (`NORMAL` / `BACTERIA` / `VIRUS`, Test `N=624`)

Test split class counts: `NORMAL = 234`, `BACTERIA = 242`, `VIRUS = 148`.

### 1.1 Seed 42 Confusion Matrices (`reports/figs/confusion_matrices_final.png`)

1. **Baseline `E1` (`93K CNN`, 25% labels — Test Macro-F1 `0.6073`, 3-seed mean `0.5878 ± 0.0186`):**
   - Confusion matrix rows (`True -> Pred [N, B, V]`):
     - `NORMAL (234)`: `[163, 35, 36]` (recall `69.7%`, precision `78.0%`)
     - `BACTERIA (242)`: `[26, 195, 21]` (recall `80.6%`, precision `62.9%`)
     - `VIRUS (148)`: **`[20, 80, 48]`** (recall **`32.4%`**, precision `45.7%`, F1 `0.3794`)
   - **Failure mechanism:** Over half of true `VIRUS` test cases (`80 / 148 = 54.1%`) are misclassified as `BACTERIA` (and `13.5%` as `NORMAL`), showing severe minority-class collapse under 25% cross-entropy without pretraining.
2. **Supervised `E7` (`ConvNeXt-Tiny`, 25% labels — Seed 42 Test Macro-F1 `0.8767`, 3-seed mean `0.8311 ± 0.0328`):**
   - Confusion matrix rows:
     - `NORMAL (234)`: `[192, 10, 32]` (recall `82.1%`, precision **`99.5%`**)
     - `BACTERIA (242)`: `[1, 229, 12]` (recall `94.6%`, precision `89.5%`)
     - `VIRUS (148)`: `[0, 17, 131]` (recall **`88.5%`**, precision `74.9%`)
   - `VIRUS -> BACTERIA` drops sharply from `54.1%` (`80/148`) to `11.5%` (`17/148`), and `VIRUS -> NORMAL` drops from `20/148` to **`0/148`**.
3. **Foundation `X1_rad_dino_trim` (25% labels — Seed 42 Test Macro-F1 `0.9032`, 3-seed mean `0.8916 ± 0.0083`):**
   - Confusion matrix rows:
     - `NORMAL (234)`: `[212, 0, 22]` (recall **`90.6%`**, precision `98.1%`, **zero `NORMAL -> BACTERIA` errors**)
     - `BACTERIA (242)`: `[3, 227, 12]` (recall `93.8%`, precision **`93.0%`**)
     - `VIRUS (148)`: `[1, 17, 130]` (recall `87.8%`, precision `79.3%`)
   - `A4_lora_raddino` (`0.8913 ± 0.0051` mean) shows nearly identical error structure (`[219, 1, 14]`, `[4, 221, 17]`, `[3, 19, 126]` on seed 42).
4. **Domain B `E8_fm` (Separate Unlabeled Pool Track — Seed 42 Test Macro-F1 `0.8863`, 3-seed mean `0.8611 ± 0.0178`):**
   - Confusion matrix rows: `[198, 6, 30]`, `[1, 234, 7]`, `[1, 20, 127]` — FixMatch improves `BACTERIA` recall to `96.7%` and `NORMAL -> BACTERIA` error down to `2.6%`, while residual confusion remains asymmetric along `NORMAL -> VIRUS` (`30`) and `VIRUS <-> BACTERIA` (`20 vs 7`).

---

## 2. Grad-CAM Shortcut & Border-Mass Audit (`results/gradcam_border_mass.json`)

Phase 1's data audit discovered a major letterboxing shortcut: MedIMeta pads wider `BACTERIA` and `VIRUS` chest X-rays with larger zero-value top/bottom bars (`border_only_logreg_default` reached `0.6785` val Macro-F1). For a spatially uniform attribution map over `224x224`, the outer `10%` frame (`0.10` margin) holds **`~35.4%`** of total image area.

| Model (Seed 42, Test `N=624`) | Overall Mean ± Std | Correct Predictions | Incorrect Predictions | `NORMAL` | `BACTERIA` | `VIRUS` |
|-------------------------------|-------------------:|--------------------:|----------------------:|---------:|-----------:|--------:|
| `E1` (Baseline 93K CNN) | **0.4798 ± 0.2266** | 0.4347 (`n=406`) | **0.5639** (`n=218`) | 0.3350 | 0.5629 | **0.5730** |
| `E7` (Supervised `ConvNeXt-Tiny`) | **0.2774 ± 0.1627** | 0.2731 (`n=552`) | 0.3108 (`n=72`) | **0.1338** | 0.3986 | 0.3065 |
| `X3_freematch_da` (Domain B) | **0.2789 ± 0.1625** | 0.2743 (`n=554`) | 0.3159 (`n=70`) | **0.1356** | 0.3998 | 0.3078 |

**Visual & Quantitative Interpretation (`reports/figs/gradcam_border_mass.png`, `reports/figs/gradcam_comparison.png`):**
- `E1` places nearly half (`48.0%`) of its total Grad-CAM mass in the outer 10% border frame — **`56.4%`** on misclassified test images and **`57.3%`** on `VIRUS` (well above the `35.4%` uniform baseline). Side-by-side maps (`gradcam_comparison.png`, e.g., Test `#234`, `#368`, `#481`) show `E1` strongly saturating the black top/bottom padding strips (`border=0.50–0.71`) and focusing directly on the `"R"` radiographic marker (`Test #7`, `#276`).
- `E7` reduces overall border mass by **42% relative** (`0.4798 -> 0.2774`), drops `NORMAL` border mass to `0.1338`, and eliminates black-bar saturation (`Test #368` drops `0.71 -> 0.26`), centering activation inside the lung fields and mediastinal region. Note that `BACTERIA` still retains `0.3986` outer-10% mass on `ConvNeXt-Tiny` partly because lateral costophrenic / lower-lobe regions sit near the 10% lateral edges in uncropped X-rays.

---

## 3. High-Confidence Misclassification Inspection (`reports/figs/misclassified_gallery.png`)

Inspection of `E7` (seed 42)'s 9 highest-confidence test errors (`max P = 0.86–0.92`) shows two distinct error regimes and **zero** high-confidence `BACTERIA <-> NORMAL` errors:
- **6/9 are `NORMAL -> VIRUS` (`P(VIRUS) = 0.86–0.92`):** Several appear to have visible `"R"`/`"K"` markers, subtle perihilar markings, or dark lateral margins.
- **3/9 are `VIRUS -> BACTERIA` (`P(BACTERIA) = 0.87–0.92`):** Two of these images appear to show external lines/tubes across the upper thorax alongside diffuse hazy opacities — a known visual overlap between viral and bacterial pediatric pneumonia on frontal radiographs (precise clinical attribution is outside our group's expertise).

---

## 4. Calibration & Temperature Scaling (`reports/figs/calibration_reliability.png`)

Validation-fitted temperature scaling preserved argmax test predictions exactly while strongly reducing ECE on CNN fine-tuning & SSL models (`reports/tables_domain_a.md`, `reports/tables_domain_b.md`):
- `E3` (`BaselineCNN` + `weighted_ls`): `0.1130 ± 0.0095 -> 0.0673 ± 0.0074`
- `E7` (`ConvNeXt-Tiny`): `0.0751 ± 0.0236 -> 0.0412 ± 0.0158` (`val_temperature=0.825` on seed 42)
- `E8_fm` (Domain B FixMatch): `0.0490 ± 0.0222 -> 0.0398 ± 0.0092` (best calibrated model overall)
- By contrast, L2-regularized scikit-learn logistic probes (`X1_rad_dino_trim`: `0.0825 -> 0.0785`; `X1_rad_dino`: `0.0717 -> 0.0812`) and `A4_lora_raddino` (`0.0683 -> 0.0842`) showed `T ≈ 0.77–1.04` fitted on the validation split, which shifted slightly differently under the `val`-vs-`test` class distribution shift ($\chi^2 = 40.19, p = 1.88 \times 10^{-9}$).

---

## 5. `S1` De-Duplicated Test Sensitivity Check (`reports/tables_dedup_sensitivity.md`)

Removing the `18` test images matching `train`/`val`/prior-test by exact SHA-256 or perceptual `pHash <= 2` (`kept = 606 / 624`) leaves every result virtually unchanged:
- `E1`: `0.5878 -> 0.5850` (`-0.0027`)
- `E7`: `0.8311 -> 0.8311` (`+0.0001`)
- `A4_lora_raddino`: `0.8913 -> 0.8907` (`-0.0006`)
- `X1_rad_dino_trim`: `0.8916 -> 0.8935` (`+0.0020`)
- `X2_rad_dino` (Domain B): `0.8983 -> 0.8986` (`+0.0003`)
- `E8_fm` (Domain B): `0.8611 -> 0.8604` (`-0.0007`)

Conclusion: Near-duplicate overlap does **not** inflate model performance or change model rankings.

---

## 6. Study Limitations (`implementation.md` §11)

1. **Single dataset / institution:** MedIMeta `pneumonia` originates from Guangzhou Women and Children's Medical Center pediatric patients (`Kermany et al., Cell 2018`); generalization to adult patients or external hospitals is untested.
2. **Distribution shift between official splits:** Test set has higher `NORMAL` share (`37.50%`) than `train` (`26.30%`) and `val` (`23.01%`), causing test macro-F1 to exceed val macro-F1 on well-regularized foundation models (`X1_rad_dino_trim`: `0.8060` val -> `0.8916` test).
3. **Residual class/label noise & clinical limits:** Differentiating bacterial vs viral pneumonia on portable pediatric CXRs is clinically ambiguous even for clinicians; our team has no radiology expertise, so Grad-CAM and error gallery notes are purely visual observations.
4. **Domain overlap caveat:** Self-supervised medical encoders (`RAD-DINO`, `BiomedCLIP`) are pretrained on large public biomedical image/literature corpora; while no label leakage exists in our splits, potential domain-style overlap with public datasets is a known methodological caveat when comparing against ImageNet-only backbones.
