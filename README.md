# CS320 P06: 3-Class Pediatric Pneumonia Classification with 25% Training Labels (MedIMeta)

Label-efficient 3-class chest X-ray classification (`NORMAL`, `BACTERIA`, `VIRUS`) on MedIMeta `pneumonia` (`disease class`) using stratified 25% subsets of the training split (`seeds 42, 123, 2026`).

## Environment Setup (Windows Local + WSL Colab CLI)

- **Local Python (`.venv`):** Python `3.12.10` with pinned dependencies in `requirements.txt` (`medimeta==0.0.6`, `torch==2.15.0`, `torchvision==0.29.2`, `scikit-learn==1.9.1`, etc.).
- **Dataset path adapter:** Raw MedIMeta files sit in `data/` (unmodified, git-ignored). A non-destructive NTFS junction `data_medimeta/pneumonia -> data` allows `MedIMeta(data_path="data_medimeta", ...)` to load cleanly. Recreate on Windows if needed:
  ```powershell
  New-Item -ItemType Directory -Path data_medimeta -Force | Out-Null
  New-Item -ItemType Junction -Path data_medimeta\pneumonia -Target (Resolve-Path data).Path
  ```
- **Colab GPU access (`google-colab-cli v0.8.1` in WSL Ubuntu):**
  ```powershell
  # Check Colab quota and active sessions from Windows via WSL stdin
  @'
  export PATH="$HOME/.local/bin:$PATH"
  colab usage
  colab sessions
  '@ | wsl -d Ubuntu -- bash

  # Run an ephemeral GPU script (auto-stops VM on exit; tested with --gpu T4 -> Tesla T4 14.56 GB)
  @'
  export PATH="$HOME/.local/bin:$PATH"
  colab run --gpu T4 --timeout 180 "/mnt/c/Users/Rayya/Documents/sem 5/ann/Classification with Limited Labeled Data/scripts/colab_gpu_probe.py"
  '@ | wsl -d Ubuntu -- bash
  ```

## Tested Local Commands

```powershell
# Run unit tests (data loading, Gate 0 splits, stratified nested subsets)
.\.venv\Scripts\pytest.exe -v

# Regenerate environment & Gate 0 report -> reports/env.md
.\.venv\Scripts\python.exe scripts/env_audit.py

# Run full Phase 1 dataset audit -> results/data_audit.json, reports/data_audit.md, reports/figs/*.png
.\.venv\Scripts\python.exe scripts/audit.py

# Probe remote Colab GPU -> results/colab_gpu_probe.json
.\.venv\Scripts\python.exe scripts/run_colab_probe.py
```

## Key Project Documents

- [implementation.md](implementation.md) — Living project plan, rules, and changelog
- [reports/env.md](reports/env.md) — Measured local/WSL/Colab hardware, package versions, and Gate 0 check
- [reports/data_audit.md](reports/data_audit.md) — Script-generated Phase 1 dataset study
- [reports/phase_0_findings.md](reports/phase_0_findings.md) & [reports/phase_1_findings.md](reports/phase_1_findings.md) — Phase findings reports
- [reports/open_questions.md](reports/open_questions.md) — Blockers and scope decisions awaiting confirmation
- [AI_USAGE.md](AI_USAGE.md) — Log of AI-generated code and verification status
