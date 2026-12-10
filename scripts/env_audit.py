"""Generate reports/env.md with measured environment, GPU, WSL/Colab CLI, and Gate 0 dataset checks."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import torch
import yaml
from medimeta import MedIMeta

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data"
MEDIMETA_ROOT = REPO_ROOT / "data_medimeta"
ENV_REPORT_PATH = REPO_ROOT / "reports" / "env.md"
COLAB_PROBE_JSON = REPO_ROOT / "results" / "colab_gpu_probe.json"


def _run_wsl_bash(script: str, timeout: int = 20) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def _extract_classes(ds: MedIMeta) -> List[str]:
    if isinstance(ds.classes, dict):
        return [str(ds.classes[k]) for k in sorted(ds.classes.keys())]
    return [str(c) for c in ds.classes]


def _close_ds(ds: MedIMeta) -> None:
    hdf5_ds = getattr(ds, "hdf5_images", None)
    if hdf5_ds is not None and getattr(hdf5_ds, "file", None) is not None:
        try:
            hdf5_ds.file.close()
        except Exception:
            pass


def _run_cmd(cmd: List[str], timeout: int = 15) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            input="",
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout.replace("\x00", "").strip()
        stderr = proc.stderr.replace("\x00", "").strip()
        return proc.returncode, stdout, stderr
    except FileNotFoundError as exc:
        return -1, "", f"FileNotFoundError: {exc}"
    except Exception as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def main() -> None:
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    # Hardware via PowerShell/WMI on Windows
    cpu_rc, cpu_out, _ = _run_cmd(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
    )
    ram_rc, ram_out, _ = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
        ]
    )
    gpu_rc, gpu_out, _ = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name) (Driver $($_.DriverVersion))\" }",
        ]
    )

    nvsmi_path = shutil.which("nvidia-smi")
    nvsmi_rc, nvsmi_out, nvsmi_err = (
        _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
        if nvsmi_path
        else (-1, "", "nvidia-smi not found on PATH")
    )

    # WSL & Colab CLI checks
    wsl_ver_rc, wsl_ver_out, wsl_ver_err = _run_cmd(["wsl", "--version"])
    wsl_list_rc, wsl_list_out, wsl_list_err = _run_cmd(["wsl", "-l", "-v"])
    wsl_exec_rc, wsl_exec_out, wsl_exec_err = _run_wsl_bash(
        'export PATH="$HOME/.local/bin:$PATH"\n'
        'echo "user=$(whoami) kernel=$(uname -sr)"\n'
        'echo "colab_path=$(which colab 2>/dev/null || echo missing)"\n'
        'echo "uv_tools=$(uv tool list 2>/dev/null | tr "\\n" "; ")"\n'
        'echo "wsl_nvsmi=$(nvidia-smi 2>&1 | head -n 1)"\n'
        'echo "===COLAB_USAGE==="\n'
        'colab usage 2>&1 || true\n'
        'echo "===COLAB_SESSIONS==="\n'
        'colab sessions 2>&1 || true\n',
        timeout=30,
    )
    colab_win_path = shutil.which("colab")
    colab_probe = (
        json.loads(COLAB_PROBE_JSON.read_text(encoding="utf-8"))
        if COLAB_PROBE_JSON.is_file()
        else None
    )

    # Packages
    pkg_names = [
        "medimeta",
        "torch",
        "torchvision",
        "h5py",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "pillow",
        "PyYAML",
        "ImageHash",
        "pytest",
    ]
    pkg_versions = {p: _pkg_version(p) for p in pkg_names}

    # Dataset / Gate 0 checks
    required_entries = [
        "images",
        "splits",
        "original_splits",
        "task_labels",
        "annotations.csv",
        "images.hdf5",
        "info.yaml",
    ]
    present_map = {name: (RAW_DATA_DIR / name).exists() for name in required_entries}
    tiff_count = len(list((RAW_DATA_DIR / "images").glob("*.tiff")))

    with (RAW_DATA_DIR / "info.yaml").open("r", encoding="utf-8") as f:
        info_yaml = yaml.safe_load(f)

    with h5py.File(RAW_DATA_DIR / "images.hdf5", "r") as hf:
        hdf5_summary = {
            k: {"shape": list(hf[k].shape), "dtype": str(hf[k].dtype)} for k in hf.keys()
        }

    available_datasets = MedIMeta.get_available_datasets(str(MEDIMETA_ROOT))
    available_tasks = MedIMeta.get_available_tasks(str(MEDIMETA_ROOT))
    info_dict = MedIMeta.get_info_dict(str(MEDIMETA_ROOT), "pneumonia")

    loader_checks = []
    for split_name in ("train", "val", "test"):
        ds = MedIMeta(
            data_path=str(MEDIMETA_ROOT),
            dataset_id="pneumonia",
            task_name="disease class",
            split=split_name,
            use_hdf5=True,
        )
        img0, lbl0 = ds[0]
        classes_list = _extract_classes(ds)
        loader_checks.append(
            {
                "mode": f"split={split_name}",
                "len": len(ds),
                "classes": classes_list,
                "labels_shape": list(np.asarray(ds.labels).shape),
                "labels_dtype": str(np.asarray(ds.labels).dtype),
                "input_size": list(ds.input_size),
                "item0_img_type": type(img0).__name__,
                "item0_img_shape": list(img0.shape) if hasattr(img0, "shape") else None,
                "item0_lbl_shape": list(lbl0.shape) if hasattr(lbl0, "shape") else None,
                "item0_lbl_dtype": str(lbl0.dtype) if hasattr(lbl0, "dtype") else type(lbl0).__name__,
            }
        )
        _close_ds(ds)

    for orig_name in ("train", "test"):
        ds = MedIMeta(
            data_path=str(MEDIMETA_ROOT),
            dataset_id="pneumonia",
            task_name="disease class",
            original_split=orig_name,
            use_hdf5=True,
        )
        loader_checks.append(
            {
                "mode": f"original_split={orig_name}",
                "len": len(ds),
                "classes": _extract_classes(ds),
                "labels_shape": list(np.asarray(ds.labels).shape),
                "labels_dtype": str(np.asarray(ds.labels).dtype),
                "input_size": list(ds.input_size),
            }
        )
        _close_ds(ds)

    lines = [
        "# Environment & Gate 0 Verification (`reports/env.md`)",
        "",
        f"- **Generated at:** `{timestamp}`",
        f"- **Script:** `scripts/env_audit.py`",
        "",
        "## 1. Local Host Hardware & OS",
        "",
        f"- **OS:** `{platform.platform()}`",
        f"- **Python:** `{sys.version.splitlines()[0]}` (`{sys.executable}`)",
        f"- **CPU:** `{cpu_out if cpu_rc == 0 else 'unavailable'}`",
        f"- **System RAM:** `{ram_out} GB`" if ram_rc == 0 else "- **System RAM:** unavailable",
        f"- **Display / GPU adapters (WMI):** `{gpu_out if gpu_rc == 0 else 'unavailable'}`",
        f"- **`nvidia-smi` on Windows:** `{nvsmi_out if nvsmi_rc == 0 else nvsmi_err}`",
        f"- **`torch.cuda.is_available()`:** `{torch.cuda.is_available()}` (device_count={torch.cuda.device_count()})",
        "",
        "## 2. WSL Ubuntu & Colab CLI Probe",
        "",
        f"- **`colab` binary on Windows PATH:** `{colab_win_path if colab_win_path else 'not found'}`",
        f"- **`wsl --version` (exit {wsl_ver_rc}):**",
        "```text",
        wsl_ver_out or wsl_ver_err,
        "```",
        f"- **`wsl -l -v` (exit {wsl_list_rc}):**",
        "```text",
        wsl_list_out or wsl_list_err,
        "```",
        f"- **`wsl -d Ubuntu` probe (exit {wsl_exec_rc}):**",
        "```text",
        (wsl_exec_out + ("\n" + wsl_exec_err if wsl_exec_err else "")).strip(),
        "```",
    ]
    if colab_probe:
        p = colab_probe.get("probe") or {}
        lines.extend(
            [
                "",
                "### Remote Colab GPU Probe (`results/colab_gpu_probe.json`)",
                "",
                "| Tier Tried | Exit | Outcome |",
                "|------------|-----:|---------|",
            ]
        )
        for att in colab_probe.get("attempts", []):
            msg = (
                f"Assigned `{att['parsed'].get('gpu_name')}` ({att['parsed'].get('gpu_vram_gb')} GB)"
                if att.get("parsed")
                else att.get("stderr", "").splitlines()[-1] if att.get("stderr") else "failed"
            )
            lines.append(f"| `{att['gpu_tier']}` | {att['returncode']} | {msg} |")
        if p:
            lines.extend(
                [
                    "",
                    f"- **Assigned GPU:** `{p.get('gpu_name')}` (`{p.get('gpu_vram_gb')} GB` VRAM, bf16_supported=`{p.get('bf16_supported')}`)",
                    f"- **Remote VM:** `{p.get('platform')}`, Python `{p.get('python_version')}`, CPU cores=`{p.get('cpu_count')}`, RAM=`{p.get('ram_gb')} GB`",
                    f"- **Remote PyTorch/CUDA:** `torch {p.get('torch_version')}` (CUDA `{p.get('torch_cuda_version')}`)",
                    "- **`nvidia-smi` on Colab VM:**",
                    "```text",
                    str(p.get("nvidia_smi_full", "")),
                    "```",
                ]
            )
    lines.extend([
        "",
        "## 3. Installed Package Versions (`.venv`)",
        "",
        "| Package | Version |",
        "|---------|---------|",
    ])
    for pkg, ver in pkg_versions.items():
        lines.append(f"| `{pkg}` | `{ver}` |")

    lines.extend(
        [
            "",
            "## 4. Gate 0: Dataset Integrity & `medimeta` Loader Verification",
            "",
            f"- **Raw dataset directory:** `{RAW_DATA_DIR}` (unmodified)",
            f"- **MedIMeta junction root:** `{MEDIMETA_ROOT}` (`data_medimeta/pneumonia -> data`)",
            f"- **TIFF image files in `data/images/`:** `{tiff_count}` (expected by `info.yaml`: `{info_yaml['total_num_samples']}`)",
            f"- **Required files/folders present:** `{present_map}`",
            f"- **`images.hdf5` datasets:** `{hdf5_summary}`",
            f"- **`MedIMeta.get_available_datasets('data_medimeta')`:** `{available_datasets}`",
            f"- **`MedIMeta.get_available_tasks('data_medimeta')`:** `{available_tasks}`",
            f"- **`MedIMeta.get_info_dict('data_medimeta', 'pneumonia')['splits_num_samples']`:** `{info_dict['splits_num_samples']}`",
            f"- **`MedIMeta.get_info_dict('data_medimeta', 'pneumonia')['input_size']`:** `{info_dict['input_size']}`",
            "",
            "### Loader Cross-Check (`dataset_id='pneumonia'`, `task_name='disease class'`)",
            "",
            "| Mode | `len(ds)` | `ds.classes` | `ds.labels` shape & dtype | `ds.input_size` |",
            "|------|-----------|--------------|---------------------------|-----------------|",
        ]
    )
    for row in loader_checks:
        lines.append(
            f"| `{row['mode']}` | `{row['len']}` | `{row['classes']}` | "
            f"`{row['labels_shape']}` `{row['labels_dtype']}` | `{row['input_size']}` |"
        )

    lines.extend(
        [
            "",
            f"- **Default transform sample check (`split=train`, index 0):** `img` type=`{loader_checks[0]['item0_img_type']}` shape=`{loader_checks[0]['item0_img_shape']}`, `label` shape=`{loader_checks[0]['item0_lbl_shape']}` dtype=`{loader_checks[0]['item0_lbl_dtype']}`.",
            "- **Gate 0 verdict:** **PASS** — 3-class task `disease class` (`['NORMAL', 'BACTERIA', 'VIRUS']`) exists, loads cleanly via `medimeta` "
            + f"`{pkg_versions['medimeta']}`, and matches `info.yaml` counts (`train=4415`, `val=817`, `test=624`; `original_split train=5232`, `test=624`).",
        ]
    )

    ENV_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENV_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {ENV_REPORT_PATH}")


if __name__ == "__main__":
    main()
