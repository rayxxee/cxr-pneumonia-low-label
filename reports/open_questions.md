# Open Questions & Resolution Log (`reports/open_questions.md`)

All open questions raised during Phase 0 and Phase 1 have been resolved by user direction and verified experimentally.

## 1. Colab Storage, Authentication & GPU Tier — RESOLVED

- **Resolution:**
  - User approved `colab upload` / `colab download` via authenticated WSL `google-colab-cli v0.8.1` (`colab_manager.py`, 20 MB chunked transfer for `data_bundle.tar.gz`) with automatic GPU fallback order **`A100 -> L4 -> G4 -> T4`**.
  - `NVIDIA L4` (`22.03 GB`) executed Stage A foundation-embedding extraction and Phase 2 initial benchmarks (`E1`, `E0`); `Tesla T4` (`14.56 GB`) executed all 3-seed Stage B1/B2/C training and `--final` checkpoint evaluations.
  - **TPU (`V5E1` / `V6E1`) Evaluation:** Account eligibility and `colab new --tpu` support were verified. Retained CUDA GPU fallback (`A100 -> L4 -> G4 -> T4`) because PyTorch on TPU (`torch_xla`) drops CUDA AMP, requires static tensor shapes (`drop_last=True` would alter exact `1,104`-sample stratified counts), and incurs `30–90s` XLA graph compilation overhead per model/seed across short `18`-batch epochs, FixMatch dynamic masks, and HF `RAD-DINO` + LoRA.
  - Final active Colab session count = `0` (`149.50` compute units remaining).

## 2. Gate for 75% Unlabeled Pool (§9.1) — RESOLVED (Separate Domain Track)

- **Resolution:**
  - User approved running the `75%` unlabeled training pool (`3,311` images without ground-truth labels) as a **strictly separated Domain B track** (`results/domain_b/`, `results/final/domain_b/`, `reports/tables_domain_b.md`), reported independently from strictly-supervised 25% Domain A models (`results/domain_a/`, `results/final/domain_a/`, `reports/tables_domain_a.md`).
  - Zero hidden-label leakage verified via `tests/test_semisup_no_leak.py` (`3/3` passed); hidden labels were read-only logged in `pseudo_label_diagnostics_hidden_eval_only`.
  - Stretch experiment `E9` (from-scratch SimCLR) was dropped per `implementation.md` §9.3 priority order.

## 3. Phase 1 Data-Driven Ablations (§7 Rules 1, 3, 4, 5) — RESOLVED

- **Resolution:**
  - **Border/Letterbox (`A1_trim`) & Intensity Norm (`A2_norm`) & Stratified Sampling (`A3_stratified`):** Tested as controlled ablations on validation seed 42 while keeping Baseline `E1` unmodified on raw `224x224` inputs. `raw` won for `ConvNeXt-Tiny` (`E7`: `0.8170` vs `A1_trim` `0.8141`, `A2_norm` `0.8085`, `A3_stratified` `0.8099`), whereas `letterbox_trim` improved `RAD-DINO` across all 3 validation seeds (`X1_rad_dino_trim`: `0.8060 ± 0.0070` vs raw `0.7978 ± 0.0041`).
  - **Grad-CAM Border-Mass Audit:** Quantified on `N=624` test images (`results/gradcam_border_mass.json`), proving `E1` relied heavily on borders (`0.4798`, `0.5639` on errors) whereas `E7` dropped border mass by `42%` relative (`0.2774`).
  - **De-duplicated Test (`S1`):** Post-hoc sensitivity check (`kept=606/624`, `reports/tables_dedup_sensitivity.md`) confirmed all conclusions hold within `<= 0.0032` Macro-F1.
