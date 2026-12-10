# Phase 0 Findings: Environment, Colab CLI & Gate 0 Dataset Verification

- **Evidence artifacts:** `reports/env.md`, `results/colab_gpu_probe.json`, `requirements.txt`, `tests/test_data_subsets.py`.

## 1. Local Environment (Windows 11 + `.venv`)

- **Host:** Windows 11 (`10.0.26300`), `Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz`, `15.78 GB` RAM, `Intel(R) UHD Graphics` only (`nvidia-smi` absent, `torch.cuda.is_available() == False`).
- **Virtual environment:** `.venv` (Python `3.12.10`), frozen in `requirements.txt`. Key installed packages: `medimeta==0.0.6`, `torch==2.15.0`, `torchvision==0.29.2`, `h5py==3.16.0`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `imagehash==4.3.2`, `pytest==9.2.0`.

## 2. WSL Ubuntu & Colab CLI Findings

- **CLI discovered:** `google-colab-cli v0.8.1` installed in WSL Ubuntu at `/home/rayyan/.local/bin/colab` (`uv tool list`). Authenticated via OAuth2 with `189.46` compute units remaining and `0` active sessions.
- **Account GPU/TPU entitlements (`colab.log`):** `eligibleGpus=["G4", "A100", "L4", "T4"]`, `ineligibleGpus=["H100"]`, `eligibleTpus=["V6E1", "V5E1"]`.
- **GPU probe (`scripts/run_colab_probe.py` -> `results/colab_gpu_probe.json`):**
  - `colab run --gpu A100`: failed (`exit=1`, HTTP 503 — capacity unavailable or first-time browser Colab ToS acceptance needed).
  - `colab run --gpu L4`: failed (`exit=1`, HTTP 503 — same message).
  - `colab run --gpu T4`: **succeeded (`exit=0`)**, allocating **`Tesla T4` (`15360 MiB` = `14.56 GB` VRAM)**, driver `580.82.07`, CUDA `13.0`, `torch 2.14.1+cu130`, `bf16_supported=True`, Python `3.13.18`, `2` CPU cores, `12.67 GB` RAM, `236 GB` disk. Ephemeral VM auto-stopped cleanly (`0` active sessions afterward, `189.46` compute units unchanged at report time).
- **Important CLI constraint (`colab skill`):** `colab run`, `colab new/exec/stop`, `colab upload`, `colab download`, `colab install`, `colab sessions`, and `colab usage` work non-interactively. **`colab drivemount` and `colab auth` require an interactive TTY.**

## 3. Gate 0 Dataset Verification (Existing Local Data, No Re-Download)

- **Raw files (`data/`, untouched):** all expected files present (`images/` with `5856` `.tiff` files, `splits/`, `original_splits/`, `task_labels/`, `annotations.csv` with `5856` rows, `images.hdf5` shape `[5856, 224, 224]` `uint8`, `info.yaml`).
- **Path adapter:** raw files sit directly in `data/` rather than `data/pneumonia/`, so a non-destructive NTFS junction `data_medimeta/pneumonia -> data` was created; `p06.data.resolve_medimeta_data_path` enforces this layout.
- **`medimeta==0.0.6` API facts verified:**
  - `dataset_id = "pneumonia"`, 3-class `task_name = "disease class"` (`MULTICLASS_CLASSIFICATION`).
  - `ds.classes` is a `dict`: `{0: 'NORMAL', 1: 'BACTERIA', 2: 'VIRUS'}` (not a `list`).
  - Loader counts match `info.yaml` and `annotations.csv` exactly: `split=train` (`4415`), `split=val` (`817`), `split=test` (`624`); `original_split=train` (`5232`), `original_split=test` (`624`).
- **Unit tests:** `.venv\Scripts\pytest.exe tests/test_data_subsets.py -v` passed `6/6` tests (Gate 0 splits/classes, nestedness `10% ⊂ 25% ⊂ 50% ⊂ 100%`, disjoint `25%/75%` partition, exact per-class counts, determinism across seeds `42, 123, 2026`).
- **Gate 0 verdict:** **PASS.**
