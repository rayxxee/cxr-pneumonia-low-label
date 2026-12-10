# Open Questions & Decisions Needed (`reports/open_questions.md`)

Questions below require user confirmation before changing project scope, uploading data, or launching long/gated runs (`implementation.md` §1.4, §1.5, §7, §9.1).

## 1. Colab Storage, Authentication & GPU Tier (Blocking Heavy GPU Runs)

- **Context (`reports/env.md`, `results/colab_gpu_probe.json`):**
  - `google-colab-cli v0.8.1` is authenticated inside WSL Ubuntu (`189.46` compute units; eligible GPUs: `G4, A100, L4, T4`; ineligible: `H100`).
  - `colab run --gpu T4` succeeded (`Tesla T4`, `14.56 GB` VRAM, `torch 2.14.1+cu130`, CUDA `13.0`).
  - `colab run --gpu A100` and `--gpu L4` returned **HTTP 503** with the message: *"If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may be temporarily unavailable..."*
  - `colab drivemount` and `colab auth` require an interactive TTY and cannot be executed non-interactively by the agent (`colab skill`).
- **Questions:**
  1. **Storage & checkpointing:** How do you want dataset staging (`data/images.hdf5`, ~280 MB + split/label files) and epoch checkpoints handled on Colab?
     - *Option A:* Use `colab upload` (or a private Drive folder you mount once interactively) to stage `images.hdf5` + metadata for `colab new` / `colab exec` / `colab run`, and `colab download` to pull back JSON results and checkpoints.
     - *Option B:* Use a private GitHub repo + Google Drive runner notebook (`implementation.md` §3.3), where you mount Drive interactively once.
  2. **A100/L4 availability:** Have you accepted the Colab Terms of Service in a browser at `https://colab.research.google.com/`? Should we retry `A100`/`L4` once you confirm, or proceed directly with `Tesla T4` (`14.56 GB` VRAM)?

## 2. Gate for 75% Unlabeled Pool (§9.1)

- **Context (`implementation.md` §1.3, §9.1):** Experiments **E8, X2, X3, and E9** use the remaining 75% (`3,311` images) of the training split without labels.
- **Question:** Has your instructor confirmed that using the unlabeled 75% pool (without labels) is permitted? Until confirmed, we will build and unit-test SSL code only and will not run E8/X2/X3/E9 for reportable results.

## 3. Data-Driven Scope & Ablation Proposals (From Phase 1 Audit)

All findings below are recorded in `reports/data_audit.md` and `results/data_audit.json`. Predefined `train`/`val`/`test` splits remain untouched.

1. **Border / Letterbox Shortcut Ablation (Triggered by §7 Rule 4):**
   - `border_only_logreg_default` (outer `22 px` frame only, interior `180x180` zeroed) achieves `0.6785` val macro-F1 (100% train) and `0.6622 ± 0.0106` (25% train), vs `0.3333` uniform chance.
   - `metadata_aspect_size_logreg_balanced` (`original_image_ratio`, `orig_w`, `orig_h`) achieves `0.6066` (100% train) / `0.6019 ± 0.0083` (25% train) because MedIMeta letterboxes wide X-rays (`BACTERIA` ratio median `1.480`, `VIRUS` `1.506`, `NORMAL` `1.223`) with black `0`-pixel bars (`frac_zero`: `NORMAL 23.59%`, `BACTERIA 33.28%`, `VIRUS 36.04%`).
   - **Question:** Approve adding a **controlled border-masking / lung-region crop ablation** for proposed models (keeping baseline B-25 unmodified on raw `224x224` inputs)?

2. **Intensity Normalization Ablation (Triggered by §7 Rule 5):**
   - `global_intensity_logreg_balanced` achieves `0.6566` val macro-F1 (100% train) / `0.6502 ± 0.0112` (25% train), and `per_image_mean` differs strongly across classes (Kruskal-Wallis $H=671.90$, $p=1.25 \times 10^{-146}$).
   - **Question:** Approve adding a **controlled per-image intensity normalization ablation** (e.g., non-zero pixel z-score or CLAHE) for proposed models, while leaving baseline B-25 unmodified?

3. **De-duplicated Test Side Analysis (Triggered by §7 Rule 1):**
   - `patient_id` overlap across `train`/`val`/`test` is `0`, and cross-split exact SHA-256 duplicates are `0`, but `pHash d <= 2` finds `9` `test` images near-matching `train` (`4` matching `val`) and `3` `test-test` exact SHA-256 pairs (`2` `val-val`, `26` `train-train`).
   - **Question:** Approve adding an auxiliary **"de-duplicated (`pHash d <= 2` / SHA-256 removed) test" side analysis** in Phase 3/4 alongside the unchanged official `624`-image test evaluation?

4. **Stratified Batch Sampling Ablation (Triggered by §7 Rule 3):**
   - `VIRUS` is `25.98%` of train (`287` images at 25%) vs `47.72%` `BACTERIA` (`527` images, `1.84x` ratio).
   - **Question:** Confirm whether to include a stratified/balanced batch-sampling ablation alongside class-weighted loss (E3/E4/E7) if `VIRUS` recall lags.
