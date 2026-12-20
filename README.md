# CS320 P06: 3-Class Pediatric Pneumonia Classification with 25% Training Labels (MedIMeta)

Label-efficient 3-class chest X-ray classification (`NORMAL`, `BACTERIA`, `VIRUS`) on MedIMeta `pneumonia` (`task_name="disease class"`) using stratified 25% training subsets (`1,104` labeled images, seeds `42, 123, 2026`). Strictly separates **Domain A (25% Labeled Only)** and **Domain B (Separate 75% Unlabeled Pool Track)** with validation-only selection (`macro_f1`) and a single-read `--final` test-access guard.

---

## Key Observed Results (Mean ± Std Across 3 Seeds)

- **Domain A (25% Labeled Only, `reports/tables_domain_a.md`):**
  - `E1` Baseline 93K CNN (25%): `0.5878 ± 0.0186` test Macro-F1 (`VIRUS F1=0.3339`)
  - `E0` Baseline 93K CNN (100% ref): `0.6912 ± 0.0205` test Macro-F1
  - `E7` Supervised `ConvNeXt-Tiny` (`light` aug + `weighted_ls`): `0.8311 ± 0.0328` test Macro-F1 (`Cal ECE=0.0412`)
  - `A4_lora_raddino` (`RAD-DINO` + LoRA `r=8`, `0.30M` trainable): `0.8913 ± 0.0051` test Macro-F1 (`AUROC=0.9743`)
  - `X1_rad_dino_trim` (best `X1` on val: `0.8060`, `letterbox_trim` + Logistic probe): `0.8916 ± 0.0083` test Macro-F1 (`AUROC=0.9746`; `+0.3019` over `E1`, `p=0.0000`)
- **Domain B (Separate 75% Unlabeled Track, `reports/tables_domain_b.md`):**
  - `E8_fm` (FixMatch EMA on `E7`): `0.8611 ± 0.0178` test Macro-F1 (`Cal ECE=0.0398`, `pseudo_acc=0.928–0.970`)
  - `X3_freematch_da` (FreeMatch + Distribution Alignment): `0.8503 ± 0.0215` test Macro-F1
  - `X2_rad_dino` (Self-training on `RAD-DINO`): `0.8983 ± 0.0018` test Macro-F1 (`p=0.2600` vs `X1_rad_dino`)
- **Grad-CAM Border-Mass Reduction (`results/gradcam_border_mass.json`):** Outer-10% frame attribution dropped from `0.4798` (`E1`, `0.5639` on errors) to `0.2774` (`E7`).

---

## Environment Setup (Windows Local + WSL Colab CLI)

- **Local Python (`.venv`):** Python `3.12.10` with pinned dependencies in `requirements.txt` (`medimeta==0.0.6`, `torch==2.15.0`, `torchvision==0.29.2`, `scikit-learn==1.9.1`).
- **Dataset junction:** Original MedIMeta files live untouched in `data/` (git-ignored). `data_medimeta/pneumonia -> data` allows `MedIMeta(data_path="data_medimeta", ...)` to load cleanly:
  ```powershell
  New-Item -ItemType Directory -Path data_medimeta -Force | Out-Null
  New-Item -ItemType Junction -Path data_medimeta\pneumonia -Target (Resolve-Path data).Path
  ```
- **Checkpoints & Caches:** Trained `.pt` weights (`checkpoints/`) and extracted `.npz` embeddings (`cache/embeddings/`) are stored locally outside git via `.gitignore`.

---

## Verified Local & Colab Commands

```powershell
# 1. Run full unit & no-leakage test suite (20 tests)
.\.venv\Scripts\pytest.exe -v

# 2. Environment audit & Phase 1 dataset study
.\.venv\Scripts\python.exe scripts/env_audit.py
.\.venv\Scripts\python.exe scripts/audit.py

# 3. Run remote Colab GPU training stages (A100 -> L4 -> G4 -> T4 via WSL colab CLI)
.\.venv\Scripts\python.exe -u scripts/run_phase3.py --stage a --keep
.\.venv\Scripts\python.exe -u scripts/run_phase3.py --stage b1 --keep
.\.venv\Scripts\python.exe -u scripts/run_phase3.py --stage b2 --keep
.\.venv\Scripts\python.exe -u scripts/run_phase3.py --stage c --keep
.\.venv\Scripts\python.exe -u scripts/run_phase3.py --stage final

# 4. Run any single experiment locally or via p06.run CLI
.\.venv\Scripts\python.exe -m p06.run --exp E1 --seed 42 --config configs/E1.yaml

# 5. Regenerate Phase 4 tables & figures directly from saved JSONs
.\.venv\Scripts\python.exe -u scripts/make_report_tables.py
.\.venv\Scripts\python.exe -u scripts/make_figures.py

# 6. Demo smoke test (saves demo/smoke_overlay.png) or launch Gradio UI
.\.venv\Scripts\python.exe -u demo/app.py --smoke
.\.venv\Scripts\python.exe -u demo/app.py --tag E7 --seed 42
```

---

## Repository Map

- `p06/` — Core package: `data.py`, `models.py`, `metrics.py`, `train.py`, `features.py`, `semisup.py`, `analysis.py`, `run.py`
- `configs/` — YAML experiment configs for `E0`–`E8`, `X1`–`X3`, `A1`–`A4`, `E10`
- `scripts/` — `env_audit.py`, `audit.py`, `fetch_literature.py`, `colab_manager.py`, `run_phase2.py`, `extract_all_embeddings.py`, `run_phase3.py`, `eval_final_checkpoints.py`, `make_report_tables.py`, `make_figures.py`
- `tests/` — 20 pytest unit/sanity/no-leak/demo tests
- `demo/app.py` — Grad-CAM + calibrated inference demo (course project demo only; not a medical device)
- `results/` — Script outputs (`domain_a/`, `domain_b/`, `final/`, `summary_tables.json`, `gradcam_border_mass.json`, `run_log.md`, `tuning_log.md`, `test_access.log`)
- `reports/` — `env.md`, `data_audit.md`, `literature_notes.md`, `phase_0_findings.md`–`phase_4_error_analysis.md`, `final_report_support.md`, `open_questions.md`, `tables_*.md`, `figs/*.png`
- `overleaf_report/` — NUST CS320 Overleaf LaTeX Technical Report (`main.tex`, `references.bib`, `figs/`, compiled `CS320_P06_Technical_Report.pdf`, and ready-to-upload `CS320_P06_Overleaf_Report.zip`)
- `overleaf_presentation/` — NUST CS320 7-Minute Beamer Presentation & Viva Guide (`slides.tex`, `figs/`, compiled `CS320_P06_Presentation_Slides.pdf`, `CS320_P06_Overleaf_Presentation.zip`, and `speaker_notes_and_viva_prep.md`)
- `implementation.md` & `AI_USAGE.md` — Project rules, changelog, and AI provenance log
