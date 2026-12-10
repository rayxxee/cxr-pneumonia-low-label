"""Remote Colab GPU & runtime probe (executed on Colab VM via `colab run`)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys


def _run(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return (proc.stdout or proc.stderr).strip()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def main() -> None:
    import torch

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else None
    )
    bf16_supported = bool(cuda_ok and torch.cuda.is_bf16_supported())

    ram_gb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024**2), 2)
                    break
    except Exception:
        pass

    payload = {
        "platform": platform.platform(),
        "python_version": sys.version.splitlines()[0],
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "bf16_supported": bf16_supported,
        "nvidia_smi_csv": _run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ]
        ),
        "nvidia_smi_full": _run(["nvidia-smi"]),
        "df_content": _run(["df", "-h", "/content"]),
        "colab_bin": shutil.which("nvidia-smi"),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
