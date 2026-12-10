# Environment & Gate 0 Verification (`reports/env.md`)

- **Generated at:** `2026-12-10T13:35:07+05:00`
- **Script:** `scripts/env_audit.py`

## 1. Local Host Hardware & OS

- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]` (`C:\Users\Rayya\Documents\sem 5\ann\Classification with Limited Labeled Data\.venv\Scripts\python.exe`)
- **CPU:** `Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz`
- **System RAM:** `15.78 GB`
- **Display / GPU adapters (WMI):** `Intel(R) UHD Graphics (Driver 31.0.101.2140)`
- **`nvidia-smi` on Windows:** `nvidia-smi not found on PATH`
- **`torch.cuda.is_available()`:** `False` (device_count=0)

## 2. WSL Ubuntu & Colab CLI Probe

- **`colab` binary on Windows PATH:** `not found`
- **`wsl --version` (exit 0):**
```text
WSL version: 2.6.3.0

Kernel version: 6.6.87.2-1

WSLg version: 1.0.71

MSRDC version: 1.2.6353

Direct3D version: 1.611.1-81528511

DXCore version: 10.0.26100.1-240331-1435.ge-release

Windows version: 10.0.26300.9974
```
- **`wsl -l -v` (exit 0):**
```text
NAME              STATE           VERSION

* docker-desktop    Stopped         2

  Ubuntu            Stopped         2
```
- **`wsl -d Ubuntu` probe (exit 0):**
```text
user=rayyan kernel=Linux 6.6.87.2-microsoft-standard-WSL2
colab_path=/home/rayyan/.local/bin/colab
uv_tools=google-colab-cli v0.8.1;- colab;
wsl_nvsmi=bash: line 5: nvidia-smi: command not found
===COLAB_USAGE===
Current balance: 189.46 compute units
Usage rate: 0.00/hr
Active assignments: 0
===COLAB_SESSIONS===
[colab] No active sessions found on server.
```

### Remote Colab GPU Probe (`results/colab_gpu_probe.json`)

| Tier Tried | Exit | Outcome |
|------------|-----:|---------|
| `A100` | 1 | [colab] Backend returned HTTP 503 while allocating A100. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry, try another accelerator, or check `colab sessions`. |
| `L4` | 1 | [colab] Backend returned HTTP 503 while allocating L4. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry, try another accelerator, or check `colab sessions`. |
| `T4` | 0 | Assigned `Tesla T4` (14.56 GB) |

- **Assigned GPU:** `Tesla T4` (`14.56 GB` VRAM, bf16_supported=`True`)
- **Remote VM:** `Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]`, CPU cores=`2`, RAM=`12.67 GB`
- **Remote PyTorch/CUDA:** `torch 2.14.1+cu130` (CUDA `13.0`)
- **`nvidia-smi` on Colab VM:**
```text
Thu Dec 10 08:33:15 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   36C    P0             26W /   70W |     107MiB /  15360MiB |      4%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            1908      C   /usr/bin/python3                        104MiB |
+-----------------------------------------------------------------------------------------+
```

## 3. Installed Package Versions (`.venv`)

| Package | Version |
|---------|---------|
| `medimeta` | `0.0.6` |
| `torch` | `2.15.0` |
| `torchvision` | `0.29.2` |
| `h5py` | `3.16.0` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.2` |
| `scipy` | `1.18.1` |
| `scikit-learn` | `1.9.1` |
| `matplotlib` | `3.11.2` |
| `pillow` | `13.0.0` |
| `PyYAML` | `6.0.4` |
| `ImageHash` | `4.3.2` |
| `pytest` | `9.2.0` |

## 4. Gate 0: Dataset Integrity & `medimeta` Loader Verification

- **Raw dataset directory:** `C:\Users\Rayya\Documents\sem 5\ann\Classification with Limited Labeled Data\data` (unmodified)
- **MedIMeta junction root:** `C:\Users\Rayya\Documents\sem 5\ann\Classification with Limited Labeled Data\data_medimeta` (`data_medimeta/pneumonia -> data`)
- **TIFF image files in `data/images/`:** `5856` (expected by `info.yaml`: `5856`)
- **Required files/folders present:** `{'images': True, 'splits': True, 'original_splits': True, 'task_labels': True, 'annotations.csv': True, 'images.hdf5': True, 'info.yaml': True}`
- **`images.hdf5` datasets:** `{'images': {'shape': [5856, 224, 224], 'dtype': 'uint8'}}`
- **`MedIMeta.get_available_datasets('data_medimeta')`:** `['pneumonia']`
- **`MedIMeta.get_available_tasks('data_medimeta')`:** `{'pneumonia': ['pneumonia presence', 'disease class']}`
- **`MedIMeta.get_info_dict('data_medimeta', 'pneumonia')['splits_num_samples']`:** `{'train': 4415, 'val': 817, 'test': 624}`
- **`MedIMeta.get_info_dict('data_medimeta', 'pneumonia')['input_size']`:** `[1, 224, 224]`

### Loader Cross-Check (`dataset_id='pneumonia'`, `task_name='disease class'`)

| Mode | `len(ds)` | `ds.classes` | `ds.labels` shape & dtype | `ds.input_size` |
|------|-----------|--------------|---------------------------|-----------------|
| `split=train` | `4415` | `['NORMAL', 'BACTERIA', 'VIRUS']` | `[4415]` `int64` | `[1, 224, 224]` |
| `split=val` | `817` | `['NORMAL', 'BACTERIA', 'VIRUS']` | `[817]` `int64` | `[1, 224, 224]` |
| `split=test` | `624` | `['NORMAL', 'BACTERIA', 'VIRUS']` | `[624]` `int64` | `[1, 224, 224]` |
| `original_split=train` | `5232` | `['NORMAL', 'BACTERIA', 'VIRUS']` | `[5232]` `int64` | `[1, 224, 224]` |
| `original_split=test` | `624` | `['NORMAL', 'BACTERIA', 'VIRUS']` | `[624]` `int64` | `[1, 224, 224]` |

- **Default transform sample check (`split=train`, index 0):** `img` type=`Tensor` shape=`[1, 224, 224]`, `label` shape=`[]` dtype=`torch.int64`.
- **Gate 0 verdict:** **PASS** — 3-class task `disease class` (`['NORMAL', 'BACTERIA', 'VIRUS']`) exists, loads cleanly via `medimeta` `0.0.6`, and matches `info.yaml` counts (`train=4415`, `val=817`, `test=624`; `original_split train=5232`, `test=624`).
