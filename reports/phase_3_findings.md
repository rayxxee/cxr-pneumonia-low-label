# Phase 3 Findings Report (`reports/phase_3_findings.md`)

**Task:** CS320 P06 — 3-Class Pediatric Pneumonia Classification (`NORMAL`, `BACTERIA`, `VIRUS`) on MedIMeta `pneumonia` (`task_name="disease class"`) with **25% training labels** across three stratified nested subset seeds (`42, 123, 2026`).
**Reporting Principle:** **Domain A (25% Labeled Only)** and **Domain B (25% Labeled + 75% Unlabeled Pool)** are strictly separated per `implementation.md` §9.1 and user directive. Every figure below is taken verbatim from script-generated tables (`reports/tables_*.md`, `results/tuning_log.md`, `results/run_log.md`, `results/final/**/*.json`).

---

## 1. Domain A — Strictly Supervised & Pretrained Models (25% Labels Only + 100% Reference `E0`)

Validation selection used `macro_f1` only (`implementation.md` §7 under `val`-vs-`test` class shift). Test metrics were evaluated **once** per `(config, seed)` via `--final` (`results/test_access.log`, `87` total single-read entries).

### 1.1 Main Comparison (Mean ± Std over Seeds `42, 123, 2026`)

| Exp | Description | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc | Test Acc | Test AUROC | VIRUS F1 | ECE (Raw -> Cal) |
|-----|-------------|-------------:|--------------:|-------------:|---------:|-----------:|---------:|-----------------:|
| `E1` | Baseline 93K CNN (25%, raw) | 0.6220 ± 0.0150 | 0.5878 ± 0.0186 | 0.5951 ± 0.0117 | 0.6448 ± 0.0042 | 0.8273 ± 0.0075 | 0.3339 ± 0.0507 | 0.0749 -> 0.0782 |
| `E0` | Baseline 93K CNN (100% ref) | 0.7286 ± 0.0089 | 0.6912 ± 0.0205 | 0.6879 ± 0.0210 | 0.7099 ± 0.0163 | 0.9005 ± 0.0099 | 0.6266 ± 0.0473 | 0.0968 -> 0.0781 |
| `E2` | `E1` + light aug (negative) | 0.5773 ± 0.0530 | 0.5130 ± 0.0497 | 0.5448 ± 0.0256 | 0.6079 ± 0.0147 | 0.8123 ± 0.0127 | 0.1750 ± 0.1406 | 0.0943 -> 0.0975 |
| `E3` | `E1` + `weighted_ls` (`0.05`) | 0.6649 ± 0.0037 | 0.6588 ± 0.0114 | 0.6661 ± 0.0119 | 0.6672 ± 0.0114 | 0.8396 ± 0.0027 | 0.5334 ± 0.0165 | 0.1130 -> 0.0673 |
| `E4` | `E2` aug + `E3` `weighted_ls` | 0.6550 ± 0.0044 | 0.6499 ± 0.0265 | 0.6540 ± 0.0293 | 0.6635 ± 0.0233 | 0.8270 ± 0.0086 | 0.5196 ± 0.0398 | 0.1364 -> 0.0939 |
| `E5` | Frozen `ConvNeXt-Tiny` linear head | 0.7917 ± 0.0081 | 0.8181 ± 0.0146 | 0.8164 ± 0.0146 | 0.8275 ± 0.0158 | 0.9471 ± 0.0077 | 0.7602 ± 0.0169 | 0.0791 -> 0.0553 |
| `E6` | Full fine-tune `ConvNeXt-Tiny` | 0.8161 ± 0.0027 | 0.8161 ± 0.0457 | 0.8276 ± 0.0411 | 0.8291 ± 0.0430 | 0.9595 ± 0.0073 | 0.7345 ± 0.0446 | 0.0554 -> 0.0545 |
| `E7` | `E6` `ConvNeXt-Tiny` + light aug + `weighted_ls` | **0.8172 ± 0.0073** | 0.8311 ± 0.0328 | 0.8401 ± 0.0323 | 0.8419 ± 0.0307 | 0.9613 ± 0.0078 | 0.7483 ± 0.0451 | 0.0751 -> **0.0412** |
| `A4_lora_raddino` | `RAD-DINO` + LoRA (`r=8`, `0.30M` trainable) | 0.8037 ± 0.0099 | 0.8913 ± 0.0051 | 0.8940 ± 0.0063 | 0.9012 ± 0.0042 | 0.9743 ± 0.0028 | **0.8133 ± 0.0127** | 0.0683 -> 0.0842 |
| `X1_rad_dino` | Frozen `RAD-DINO` (`raw`) + Logistic probe | 0.7978 ± 0.0041 | **0.8926 ± 0.0095** | **0.8954 ± 0.0089** | **0.9022 ± 0.0086** | 0.9724 ± 0.0030 | **0.8162 ± 0.0182** | 0.0717 -> 0.0812 |
| `X1_rad_dino_trim` | Frozen `RAD-DINO` (`letterbox_trim`) + Logistic probe | **0.8060 ± 0.0070** *(best X1 on val)* | 0.8916 ± 0.0083 | 0.8925 ± 0.0110 | **0.9022 ± 0.0068** | **0.9746 ± 0.0021** | 0.8106 ± 0.0162 | 0.0825 -> 0.0785 |
| `X1_rad_dino_norm` | Frozen `RAD-DINO` (`intensity_norm`) + probe | 0.7983 ± 0.0055 | 0.8863 ± 0.0134 | 0.8904 ± 0.0140 | 0.8958 ± 0.0120 | 0.9711 ± 0.0041 | 0.8072 ± 0.0263 | 0.0695 -> 0.0785 |
| `X1_biomedclip` | Frozen `BiomedCLIP` + Logistic probe | 0.7896 ± 0.0012 | 0.8548 ± 0.0140 | 0.8540 ± 0.0136 | 0.8681 ± 0.0132 | 0.9547 ± 0.0072 | 0.7622 ± 0.0216 | 0.0909 -> 0.0790 |
| `X1_dinov2` | Frozen `DINOv2-base` + Logistic probe | 0.7776 ± 0.0092 | 0.8181 ± 0.0103 | 0.8170 ± 0.0095 | 0.8323 ± 0.0084 | 0.9517 ± 0.0010 | 0.7195 ± 0.0231 | 0.0921 -> 0.0692 |
| `X1_densenet121` | Frozen ImageNet `DenseNet-121` + probe | 0.7842 ± 0.0087 | 0.7908 ± 0.0163 | 0.7953 ± 0.0135 | 0.8013 ± 0.0154 | 0.9431 ± 0.0041 | 0.7130 ± 0.0335 | 0.0776 -> 0.0565 |

### 1.2 Key Domain A Findings (Validation Tuning & Controlled Ablations)

1. **Simple CNN failures & cheap class-aware fix (`E1`–`E4`):**
   - Training `BaselineCNN` (`93,059` params) with only 25% labels (`E1`) collapsed on the minority `VIRUS` class (`0.3339 ± 0.0507` test F1).
   - **Negative result (`E2`):** Adding data augmentation alone (`light` `0.5057` vs `strong` `0.5044` on seed-42 val; mean test Macro-F1 `0.5130 ± 0.0497`, `VIRUS F1=0.1750`) degraded the small from-scratch CNN due to high variance / under-capacity.
   - **Loss tuning (`E3`):** On seed-42 validation (`results/tuning_log.md`), `weighted_ls` (`0.6694`) outperformed `weighted_ce` (`0.6649`), `logit_adjusted` (`0.6618`), and unweighted `label_smoothing` (`0.6126`). Across 3 seeds, `E3` boosted test Macro-F1 by **`+0.0710`** (`0.5878 -> 0.6588`) and lifted `VIRUS F1` from `0.3339 -> 0.5334` while lowering calibrated ECE (`0.0673`).
2. **Pretrained CNN backbone selection (`E5`–`E7`):**
   - Contrary to the initial intuition that lighter backbones (`ResNet-18`) always generalize better at 25% labels (`implementation.md` §9), **`ConvNeXt-Tiny`** (`27.82M` params) won validation on both frozen head (`E5`: `0.7975` vs `densenet121` `0.7849`, `resnet18` `0.7831`) and full fine-tuning (`E6`: `0.8170` vs `gradual` `0.8026`, `resnet18` `0.8020`, `densenet121` `0.7987`).
   - Combining `ConvNeXt-Tiny` + `light` aug + `weighted_ls` (`E7`) achieved `0.8172 ± 0.0073` val Macro-F1 and **`0.8311 ± 0.0328` test Macro-F1** (`+0.2411` over `E1` via pooled paired bootstrap, `95% CI [+0.2153, +0.2682]`, `p=0.0000`), already beating the `100%`-label baseline CNN `E0` (`0.6912`) by `+0.1399` using only 25% of training labels.
3. **Phase 1 Controlled Preprocessing Ablations (`A1`–`A3`, seed 42 val on best `E6` `ConvNeXt-Tiny`):**
   - `E6_convnext` raw: `0.8170` | `A1_trim` (letterbox crop): `0.8141` | `A2_norm` (per-image non-zero z-score): `0.8085` | `A3_stratified` (stratified batch sampler): `0.8099`.
   - Because `raw` edged out `A1_trim` on ImageNet-pretrained `ConvNeXt-Tiny`, `E7` retained `preprocess="raw"`. Crucially, however, `A1_trim` **consistently helped `RAD-DINO` linear probes** across all 3 seeds on validation (`0.7978 -> 0.8060`: `0.7924->0.7974`, `0.8024->0.8146`, `0.7986->0.8060`).
4. **Foundation Model Probes (`X1`) & LoRA PEFT (`A4`) — Key Comparison `X1b`:**
   - Radiology-domain SSL **`RAD-DINO`** dominated general-vision `DINOv2` (`0.8181`), ImageNet `DenseNet-121` (`0.7908`), and vision-language `BiomedCLIP` (`0.8548`).
   - On val, `X1_rad_dino_trim` was top among `X1` (`0.8060 ± 0.0070`) and reached **`0.8916 ± 0.0083` test Macro-F1** (`AUROC=0.9746`), outperforming supervised `E7` (`0.8311`) by **`+0.0608` pooled paired bootstrap** (`95% CI [+0.0430, +0.0786]`, `p=0.0000`).
   - `A4_lora_raddino` (`297,219` trainable params out of `86.88M`) matched the frozen `X1` probes closely (`0.8913 ± 0.0051` test Macro-F1 vs `0.8926` `X1_rad_dino`, lowest 3-seed test std in Domain A). Notice val-to-test shift favored `RAD-DINO` (`~0.806` val -> `~0.892` test) because the MedIMeta test split is cleaner/more balanced across classes than validation.
5. **Label-Efficiency Learning Curve (`E10`, `reports/tables_e10_learning_curve.md`):**
   - Baseline CNN (`10%/25%/50%/100%`): `0.4439 -> 0.5878 -> 0.6223 -> 0.6912` test Macro-F1.
   - Supervised `E7` (`10%/25%/50%/100%`): `0.8328 -> 0.8311 -> 0.8535 -> 0.8828` test Macro-F1.
   - `X1_rad_dino_trim` (`10%/25%/50%/100%`): **`0.8748 -> 0.8916 -> 0.9008 -> 0.9323`** test Macro-F1. With just **10% labels** (`442` images), `X1_rad_dino_trim` (`0.8748`) outperforms a `100%`-label simple CNN (`0.6912`) by `+0.1836`.

---

## 2. Domain B — Separate Track Using 75% Unlabeled Pool (`3,311` Images Without Labels)

> **Domain Separation Note:** Methods below use the remaining `3,311` training images **strictly without ground-truth labels** (`tests/test_semisup_no_leak.py` verified zero leakage). Hidden labels were recorded **read-only** in `pseudo_label_diagnostics_hidden_eval_only` purely for post-hoc scientific analysis. All CNN SSL runs (`E8_pl`, `E8_fm`, `X3_freematch_da`) initialize from `E7` (`ConvNeXt-Tiny`) so any gain over `E7` cleanly measures unlabeled data alone.

### 2.1 Domain B Results (Mean ± Std over Seeds `42, 123, 2026`)

| Exp | Method | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc | Test AUROC | VIRUS F1 | ECE (Raw -> Cal) |
|-----|--------|-------------:|--------------:|-------------:|-----------:|---------:|-----------------:|
| `E8_pl` | 3-Round Pseudo-Labeling (`E7` init, `tau=0.90`) | 0.8204 ± 0.0074 | 0.8554 ± 0.0200 | 0.8627 ± 0.0189 | 0.9644 ± 0.0057 | 0.7746 ± 0.0295 | 0.0623 -> 0.0422 |
| `E8_fm` | FixMatch + EMA (`E7` init, `tau=0.95`) | **0.8232 ± 0.0057** | **0.8611 ± 0.0178** | **0.8675 ± 0.0164** | 0.9632 ± 0.0047 | **0.7837 ± 0.0238** | 0.0490 -> **0.0398** |
| `X3_freematch_da` | FreeMatch + Distribution Alignment (`E7` init) | 0.8216 ± 0.0085 | 0.8503 ± 0.0215 | 0.8569 ± 0.0223 | 0.9636 ± 0.0063 | 0.7726 ± 0.0302 | 0.0537 -> 0.0418 |
| `X2_rad_dino` | Class-balanced self-training (`RAD-DINO` raw) | 0.7930 ± 0.0052 | **0.8983 ± 0.0018** | **0.9023 ± 0.0029** | 0.9708 ± 0.0018 | **0.8295 ± 0.0045** | 0.0911 -> 0.0900 |
| `X2_rad_dino_trim` | Class-balanced self-training (`RAD-DINO` trim) | **0.8032 ± 0.0104** | 0.8927 ± 0.0069 | 0.8969 ± 0.0086 | **0.9752 ± 0.0039** | 0.8126 ± 0.0133 | 0.0305 -> 0.0808 |
| `X2_biomedclip` | Class-balanced self-training (`BiomedCLIP`) | 0.7666 ± 0.0107 | 0.8432 ± 0.0080 | 0.8511 ± 0.0074 | 0.9594 ± 0.0022 | 0.7557 ± 0.0116 | 0.1419 -> 0.0925 |

### 2.2 Key Domain B Insights & Pseudo-Label Diagnostics

1. **SSL reliably improves the supervised `ConvNeXt-Tiny` (`E7`) model:**
   - All three SSL strategies improved over `E7` (`0.8311`): `E8_fm` gained `+0.0300` test Macro-F1 (`0.8611`, calibrated ECE dropped to **`0.0398`** — best calibration in the entire study), `E8_pl` gained `+0.0243` (`0.8554`), and `X3_freematch_da` gained `+0.0193` pooled (`0.8503`, paired bootstrap `p=0.0000`).
2. **Why `E8_fm` beat `X3_freematch_da` (`-0.0108` paired bootstrap, `p=0.0000`):**
   - Diagnostic pseudo-label logs (`reports/tables_domain_b.md`) reveal the exact mechanism: when initializing from an already-strong `E7` checkpoint (`val F1 ~ 0.817`), FixMatch's strict `tau=0.95` kept `mask_rate` selective (`0.309–0.532`) with high pseudo-label purity (**`0.9280–0.9697`**, only `24–115` `BACTERIA<->VIRUS` errors among selected unlabeled samples).
   - Conversely, FreeMatch+DA's self-adaptive thresholds accepted almost the entire unlabeled pool (`mask_rate = 0.963–0.990`), admitting substantial confirmation noise (`pseudo_acc = 0.8142–0.8316`, `473–535` `BACTERIA<->VIRUS` pseudo-label errors/epoch).
3. **Self-training on frozen foundation features (`X2`) shows diminishing returns at 25% labels:**
   - While `X2_rad_dino` achieved the highest single point estimate on test (`0.8983 ± 0.0018`), paired bootstrap vs strictly-supervised `X1_rad_dino` (`0.8926`) was **not statistically significant** (`+0.0057`, `95% CI [-0.0040, +0.0154]`, `p=0.2600`), nor was `X2_rad_dino_trim` vs `X1_rad_dino_trim` (`+0.0011`, `p=0.8130`). Once domain-pretrained `RAD-DINO` linear probes already have ~`287–527` labeled embeddings/class, pseudo-labeling unlabeled embeddings adds minimal information.

---

## 3. Infrastructure & Dropped Stretch Experiment Notes

- **Compute & Fallback Execution:** All heavy GPU runs executed on Colab (`NVIDIA L4` for Stage A embeddings and initial `E0`/`E1` benchmarks; `Tesla T4` with AMP for all 3-seed Stage B1/B2/C and `--final` evaluations), finishing with `149.50` CU remaining and `0` active sessions.
- **TPU (`V5E1` / `V6E1`) Assessment:** Kept CUDA GPU fallback (`A100 -> L4 -> G4 -> T4`) instead of porting to `torch_xla`: with `1,104` training images (`18` batches/epoch), static tensor shapes (`drop_last=True`) would alter the exact 25% stratified sample count, and `30–90s` XLA compilation + dynamic FixMatch masking + HuggingFace LoRA would erase throughput gains.
- **`E9` (From-Scratch SimCLR Stretch):** Dropped per `implementation.md` §9.3 priority order after Stage B2 and Stage C showed pretrained `ConvNeXt-Tiny` SSL (`E8_fm = 0.8611`) and `RAD-DINO` SSL representations (`X1_rad_dino_trim = 0.8916`, `A4_lora_raddino = 0.8913`) already spanned both Domain A and Domain B ceilings cleanly within Colab budget.

---

## 4. Artifact References

- Tables: [tables_domain_a.md](tables_domain_a.md), [tables_domain_b.md](tables_domain_b.md), [tables_paired_bootstrap.md](tables_paired_bootstrap.md), [tables_dedup_sensitivity.md](tables_dedup_sensitivity.md), [tables_e10_learning_curve.md](tables_e10_learning_curve.md)
- Logs & JSONs: [summary_tables.json](../results/summary_tables.json), [tuning_log.md](../results/tuning_log.md), [run_log.md](../results/run_log.md), [test_access.log](../results/test_access.log)
- Figures: [learning_curves_e10.png](figs/learning_curves_e10.png), [domain_b_ssl_diagnostics.png](figs/domain_b_ssl_diagnostics.png)
