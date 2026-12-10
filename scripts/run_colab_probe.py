"""Run scripts/colab_gpu_probe.py via WSL `google-colab-cli` and save results/colab_gpu_probe.json."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_SCRIPT = REPO_ROOT / "scripts" / "colab_gpu_probe.py"
OUT_JSON = REPO_ROOT / "results" / "colab_gpu_probe.json"


def _wsl_bash(script: str, timeout: int = 240) -> Dict[str, Any]:
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash"],
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    win_probe_path = str(PROBE_SCRIPT.resolve()).replace("\\", "/")
    # Convert Windows path to WSL /mnt/<drive>/...
    drive, rest = win_probe_path.split(":", 1)
    wsl_probe_path = f"/mnt/{drive.lower()}{rest}"

    usage_before = _wsl_bash(
        'export PATH="$HOME/.local/bin:$PATH"; colab usage; echo "===SESSIONS==="; colab sessions',
        timeout=30,
    )

    attempts: List[Dict[str, Any]] = []
    chosen_probe: Dict[str, Any] | None = None
    chosen_tier: str | None = None

    for gpu_tier in ("A100", "L4", "T4"):
        cmd = (
            'export PATH="$HOME/.local/bin:$PATH"; '
            f'colab run --gpu {gpu_tier} --timeout 180 "{wsl_probe_path}"'
        )
        res = _wsl_bash(cmd, timeout=240)
        parsed = None
        if res["returncode"] == 0 and res["stdout"]:
            try:
                # Find JSON block in stdout
                s = res["stdout"]
                start = s.find("{")
                end = s.rfind("}")
                if start != -1 and end != -1:
                    parsed = json.loads(s[start : end + 1])
            except Exception as exc:
                res["parse_error"] = f"{type(exc).__name__}: {exc}"

        attempts.append(
            {
                "gpu_tier": gpu_tier,
                "returncode": res["returncode"],
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "parsed": parsed,
            }
        )
        if res["returncode"] == 0 and parsed is not None:
            chosen_probe = parsed
            chosen_tier = gpu_tier
            break

    usage_after = _wsl_bash(
        'export PATH="$HOME/.local/bin:$PATH"; colab usage; echo "===SESSIONS==="; colab sessions',
        timeout=30,
    )

    payload = {
        "probed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "chosen_tier": chosen_tier,
        "probe": chosen_probe,
        "attempts": attempts,
        "usage_before": usage_before,
        "usage_after": usage_after,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} (chosen_tier={chosen_tier})")
    if chosen_probe:
        print(f"GPU: {chosen_probe.get('gpu_name')}, VRAM: {chosen_probe.get('gpu_vram_gb')} GB")


if __name__ == "__main__":
    main()
