"""Persistent Colab GPU session manager via WSL google-colab-cli (A100 -> L4 -> G4 -> T4)."""

from __future__ import annotations

import argparse
import base64
import json
import shlex
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION_NAME = "p06gpu"
GPU_FALLBACK_ORDER = ("A100", "L4", "G4", "T4")
RUN_LOG_PATH = REPO_ROOT / "results" / "run_log.md"


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    drive, rest = s.split(":", 1)
    return f"/mnt/{drive.lower()}{rest}"


def wsl_bash(script: str, timeout: int = 1800) -> Tuple[int, str, str]:
    clean_bytes = script.replace("\r\n", "\n").encode("utf-8")
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash"],
        input=clean_bytes,
        capture_output=True,
        timeout=timeout,
    )
    out = proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    err = proc.stderr.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    return proc.returncode, out, err


def colab_cmd(cmd: str, timeout: int = 1800) -> Tuple[int, str, str]:
    wrapped = (
        'export PATH="$HOME/.local/bin:$PATH"\n'
        f"timeout -k 10 {int(timeout)} {cmd}\n"
    )
    return wsl_bash(wrapped, timeout=timeout + 25)


def colab_exec(py_code: str, exec_timeout: int = 480) -> Tuple[int, str, str]:
    """Execute Python code on the remote Colab kernel cleanly via base64 stdin."""
    b64 = base64.b64encode(py_code.replace("\r\n", "\n").encode("utf-8")).decode("ascii")
    script = (
        'export PATH="$HOME/.local/bin:$PATH"\n'
        f"printf '%s' '{b64}' | base64 -d | timeout -k 10 {int(exec_timeout)} colab exec -s {SESSION_NAME} --timeout {int(exec_timeout)}\n"
    )
    return wsl_bash(script, timeout=exec_timeout + 30)


def ensure_session(preferred_order: Tuple[str, ...] = GPU_FALLBACK_ORDER) -> str:
    """Reuse running `p06gpu` session or allocate one following A100 -> L4 -> G4 -> T4."""
    rc, out, err = colab_cmd("colab sessions", timeout=30)
    if SESSION_NAME in out:
        print(f"[colab_manager] Reusing active session '{SESSION_NAME}'.", flush=True)
        return "reused"

    errors: List[str] = []
    for tier in preferred_order:
        print(f"[colab_manager] Trying `colab new -s {SESSION_NAME} --gpu {tier}`...", flush=True)
        try:
            rc, out, err = colab_cmd(f"colab new -s {SESSION_NAME} --gpu {tier}", timeout=120)
        except subprocess.TimeoutExpired:
            rc, out, err = 124, "", "timeout"
        if rc == 0:
            print(f"[colab_manager] Allocated GPU tier: {tier}", flush=True)
            return tier
        try:
            colab_cmd(f"colab stop -s {SESSION_NAME}", timeout=25)
        except Exception:
            pass
        errors.append(f"{tier}: rc={rc} err={(err or out).strip()}")

    raise RuntimeError("All Colab GPU tiers failed: " + " | ".join(errors))


def stop_session() -> None:
    rc, out, err = colab_cmd(f"colab stop -s {SESSION_NAME}", timeout=60)
    print(f"[colab_manager] stop '{SESSION_NAME}' rc={rc}: {out or err}")


def _build_data_tar(out_tar: Path) -> Path:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    if out_tar.is_file():
        return out_tar
    data_dir = REPO_ROOT / "data"
    include_items = [
        "images.hdf5",
        "info.yaml",
        "annotations.csv",
        "splits",
        "original_splits",
        "task_labels",
    ]
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in include_items:
            tf.add(data_dir / item, arcname=f"data/{item}")
    return out_tar


def _build_code_tar(out_tar: Path) -> Path:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for folder in ("p06", "configs", "scripts"):
            p = REPO_ROOT / folder
            if p.exists():
                tf.add(p, arcname=folder, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        for dom_dir_name in ("domain_a", "domain_b"):
            dom_dir = REPO_ROOT / "results" / dom_dir_name
            if dom_dir.exists():
                for f in dom_dir.glob("*.json"):
                    tf.add(f, arcname=str(f.relative_to(REPO_ROOT)).replace("\\", "/"))
    return out_tar


def sync_checkpoint_to_remote(rel_ckpt: str) -> None:
    """Upload a single checkpoint on demand if missing on the active Colab VM."""
    local_ckpt = REPO_ROOT / rel_ckpt
    if not local_ckpt.is_file():
        return
    remote_ckpt = f"/content/p06/{rel_ckpt.replace(chr(92), '/')}"
    sz = local_ckpt.stat().st_size
    rc, out, _ = colab_exec(
        f"import os\np={remote_ckpt!r}\nprint('CKPT_OK=' + str(os.path.isfile(p) and os.path.getsize(p) == {sz}))\n",
        exec_timeout=45,
    )
    if "CKPT_OK=True" in out:
        return
    colab_exec(
        f"import os\nos.makedirs(os.path.dirname({remote_ckpt!r}), exist_ok=True)\n",
        exec_timeout=45,
    )
    if sz > 15 * 1024 * 1024:
        _upload_large_file_chunked(local_ckpt, remote_ckpt, chunk_mb=15)
    else:
        rc, out, err = colab_cmd(
            f'colab upload -s {SESSION_NAME} "{win_to_wsl(local_ckpt)}" "{remote_ckpt}"',
            timeout=180,
        )
        if rc != 0:
            raise RuntimeError(f"Checkpoint upload failed ({rel_ckpt}): {err or out}")
    print(f"[colab_manager] Synced checkpoint {rel_ckpt} ({sz / 1e6:.1f} MB)", flush=True)


def _upload_large_file_chunked(local_file: Path, remote_path: str, chunk_mb: int = 20) -> None:
    """Upload a large file in fixed-size chunks to avoid Jupyter contents API limits/timeouts."""
    chunk_bytes = chunk_mb * 1024 * 1024
    part_dir = local_file.parent / f"{local_file.stem}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    parts: List[Path] = []
    with local_file.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            part_p = part_dir / f"part_{idx:03d}"
            part_p.write_bytes(buf)
            parts.append(part_p)
            idx += 1

    # Check which chunks are already present on Colab VM with matching size
    rc_e, out_e, _ = colab_exec(
        "import os, json\n"
        f"existing = {{i: os.path.getsize(f'/content/_upload_part_{{i:03d}}') for i in range({len(parts)}) if os.path.isfile(f'/content/_upload_part_{{i:03d}}')}}\n"
        "print('EXISTING_CHUNKS=' + json.dumps(existing))\n",
        exec_timeout=60,
    )
    existing_sizes: Dict[str, int] = {}
    for line in out_e.splitlines():
        if line.startswith("EXISTING_CHUNKS="):
            existing_sizes = json.loads(line.split("=", 1)[1])

    remote_parts: List[str] = []
    for i, part_p in enumerate(parts):
        r_part = f"/content/_upload_part_{i:03d}"
        remote_parts.append(r_part)
        expected_sz = part_p.stat().st_size
        if existing_sizes.get(str(i)) == expected_sz:
            print(f"[colab_manager] Reusing existing chunk {i + 1}/{len(parts)} ({expected_sz / 1e6:.1f} MB)")
            continue
        ok = False
        last_err = ""
        for attempt in range(3):
            try:
                rc, out, err = colab_cmd(
                    f'colab upload -s {SESSION_NAME} "{win_to_wsl(part_p)}" "{r_part}"',
                    timeout=180,
                )
            except subprocess.TimeoutExpired:
                rc, out, err = 124, "", "upload timeout"
            if rc == 0:
                ok = True
                print(f"[colab_manager] Uploaded chunk {i + 1}/{len(parts)} ({expected_sz / 1e6:.1f} MB)", flush=True)
                break
            last_err = err or out
        if not ok:
            raise RuntimeError(f"Chunk {i + 1}/{len(parts)} upload failed: {last_err}")

    reassemble_py = (
        "import os\n"
        f"parts = {remote_parts!r}\n"
        f"out_p = {remote_path!r}\n"
        "os.makedirs(os.path.dirname(out_p), exist_ok=True)\n"
        "with open(out_p, 'wb') as w:\n"
        "    for p in parts:\n"
        "        with open(p, 'rb') as r:\n"
        "            w.write(r.read())\n"
        "        os.remove(p)\n"
        "print('ASSEMBLED', os.path.getsize(out_p))\n"
    )
    rc, out, err = colab_exec(reassemble_py, exec_timeout=180)
    if rc != 0 or "ASSEMBLED" not in out:
        raise RuntimeError(f"Remote chunk reassembly failed: {err or out}")


def bootstrap_remote(upload_data: bool = True, upload_code: bool = True) -> None:
    """Stage dataset (once per VM), code bundle, MedIMeta symlink, and dependencies on Colab."""
    tmp_dir = REPO_ROOT / "cache" / "colab_bundles"
    if upload_data:
        rc_chk, out_chk, _ = colab_exec(
            "import os\nprint('HAS_DATA=' + str(os.path.isfile('/content/p06/data/images.hdf5')))\n",
            exec_timeout=60,
        )
        if rc_chk != 0:
            colab_cmd(f"colab restart-kernel -s {SESSION_NAME}", timeout=30)
            rc_chk, out_chk, _ = colab_exec(
                "import os\nprint('HAS_DATA=' + str(os.path.isfile('/content/p06/data/images.hdf5')))\n",
                exec_timeout=60,
            )
        if "HAS_DATA=True" not in out_chk:
            data_tar = _build_data_tar(tmp_dir / "data_bundle.tar.gz")
            print(f"[colab_manager] Uploading {data_tar.name} ({data_tar.stat().st_size / 1e6:.1f} MB) in 20 MB chunks...")
            _upload_large_file_chunked(data_tar, "/content/data_bundle.tar.gz", chunk_mb=20)
            rc, out, err = colab_exec(
                "import os, subprocess\n"
                "os.makedirs('/content/p06/data_medimeta', exist_ok=True)\n"
                "subprocess.run(['tar', '-xzf', '/content/data_bundle.tar.gz', '-C', '/content/p06'], check=True)\n"
                "link = '/content/p06/data_medimeta/pneumonia'\n"
                "if not os.path.lexists(link):\n"
                "    os.symlink('/content/p06/data', link)\n"
                "print('DATA_READY')\n",
                exec_timeout=180,
            )
            if rc != 0 or "DATA_READY" not in out:
                raise RuntimeError(f"Remote data unpack failed: {err or out}")

    if upload_code:
        code_tar = _build_code_tar(tmp_dir / "code_bundle.tar.gz")
        wsl_code = win_to_wsl(code_tar)
        rc, out, err = colab_cmd(
            f'colab upload -s {SESSION_NAME} "{wsl_code}" /content/code_bundle.tar.gz',
            timeout=180,
        )
        if rc != 0:
            raise RuntimeError(f"Code upload failed: {err or out}")
        rc, out, err = colab_exec(
            "import os, subprocess\n"
            "os.makedirs('/content/p06', exist_ok=True)\n"
            "subprocess.run(['tar', '-xzf', '/content/code_bundle.tar.gz', '-C', '/content/p06'], check=True)\n"
            "print('CODE_READY')\n",
            exec_timeout=90,
        )
        if rc != 0 or "CODE_READY" not in out:
            colab_cmd(f"colab restart-kernel -s {SESSION_NAME}", timeout=30)
            rc, out, err = colab_exec(
                "import os, subprocess\n"
                "os.makedirs('/content/p06', exist_ok=True)\n"
                "subprocess.run(['tar', '-xzf', '/content/code_bundle.tar.gz', '-C', '/content/p06'], check=True)\n"
                "print('CODE_READY')\n",
                exec_timeout=120,
            )
        if rc != 0 or "CODE_READY" not in out:
            raise RuntimeError(f"Remote code unpack failed: {err or out}")

    # Install needed packages once on the VM if missing
    deps_py = (
        "import importlib, subprocess, sys\n"
        "needed = []\n"
        "for mod, pkg in [('medimeta', 'medimeta'), ('open_clip', 'open-clip-torch'), ('transformers', 'transformers'), ('timm', 'timm'), ('yaml', 'pyyaml')]:\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        needed.append(pkg)\n"
        "if needed:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *needed], check=True)\n"
        "print('DEPS_OK', needed)\n"
    )
    rc, out, err = colab_exec(deps_py, exec_timeout=90)
    if rc != 0 or "DEPS_OK" not in out:
        colab_cmd(f"colab restart-kernel -s {SESSION_NAME}", timeout=30)
        rc, out, err = colab_exec(deps_py, exec_timeout=300)
    if rc != 0 or "DEPS_OK" not in out:
        raise RuntimeError(f"Remote dependency install failed: {err or out}")
    print(f"[colab_manager] Remote bootstrap OK: {out.splitlines()[-1]}", flush=True)


def append_run_log(entry: str) -> None:
    RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RUN_LOG_PATH.exists():
        RUN_LOG_PATH.write_text("# Experiment Run Log (`results/run_log.md`)\n\n| Timestamp | Exp | Seed | Domain | Status | Val Macro-F1 | GPU | Duration (s) | Notes |\n|-----------|-----|-----:|--------|--------|-------------:|-----|-------------:|-------|\n", encoding="utf-8")
    with RUN_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(entry.rstrip() + "\n")


def run_remote_job(
    exp_id: str,
    seed: int,
    config_rel: str,
    domain: str,
    result_tag: str,
    final: bool = False,
    resume: bool = False,
    download_ckpt: bool = False,
) -> Dict[str, Any]:
    """Execute one (exp, seed) job on Colab and download its JSON (and optional best checkpoint)."""
    t0 = time.perf_counter()
    # Sync latest single YAML config file (<1 KB) so dynamically generated configs work immediately
    local_cfg = REPO_ROOT / config_rel
    if local_cfg.is_file():
        colab_cmd(
            f'colab upload -s {SESSION_NAME} "{win_to_wsl(local_cfg)}" "/content/p06/{config_rel}"',
            timeout=60,
        )
    rc, out, err = -1, "", ""
    for attempt in range(2):
        use_resume = bool(resume or attempt > 0)
        py_snippet = (
            "import os, subprocess, sys\n"
            "os.chdir('/content/p06')\n"
            f"cmd = [sys.executable, '-m', 'p06.run', '--exp', {exp_id!r}, '--seed', {str(seed)!r}, '--config', {config_rel!r}"
            + (", '--resume'" if use_resume else "")
            + (", '--final'" if final else "")
            + "]\n"
            "p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)\n"
            "print(p.stdout)\n"
            "if p.returncode != 0:\n"
            "    raise RuntimeError(f'p06.run exited with {p.returncode}')\n"
        )
        try:
            rc, out, err = colab_exec(py_snippet, exec_timeout=1500)
        except subprocess.TimeoutExpired:
            rc, out, err = -1, "", "TimeoutExpired"
        if rc == 0:
            break
        err_l = (err + "\n" + out).lower()
        if attempt == 0 and (rc == 124 or any(tok in err_l for tok in ("session", "404", "401", "timeout", "connection", "pruned", "124")) or rc != 0):
            print(f"[colab_manager] Session/kernel interrupted on {result_tag} seed={seed} (rc={rc}); resetting kernel/session and retrying...", flush=True)
            colab_cmd(f"colab restart-kernel -s {SESSION_NAME}", timeout=30)
            ensure_session()
            bootstrap_remote(upload_data=True, upload_code=True)
            if local_cfg.is_file():
                colab_cmd(
                    f'colab upload -s {SESSION_NAME} "{win_to_wsl(local_cfg)}" "/content/p06/{config_rel}"',
                    timeout=60,
                )
            continue
        break
    dur = round(time.perf_counter() - t0, 2)
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    if rc != 0:
        append_run_log(f"| {ts} | {result_tag} | {seed} | {domain} | FAILED (rc={rc}) | TBD | Colab | {dur} | {(err or out)[-120:].replace('|', '/')} |")
        raise RuntimeError(f"Remote job failed ({result_tag} seed={seed}):\nOUT:\n{out}\nERR:\n{err}")

    # Download validation JSON
    rel_json = f"results/{domain}/{result_tag}_seed{seed}.json"
    local_json = REPO_ROOT / rel_json
    local_json.parent.mkdir(parents=True, exist_ok=True)
    rc_dl, dl_out, dl_err = colab_cmd(
        f'colab download -s {SESSION_NAME} "/content/p06/{rel_json}" "{win_to_wsl(local_json)}"',
        timeout=120,
    )
    if rc_dl != 0:
        raise RuntimeError(f"Download failed for {rel_json}: {dl_err or dl_out}")

    if final:
        rel_final = f"results/final/{domain}/{result_tag}_seed{seed}.json"
        local_final = REPO_ROOT / rel_final
        local_final.parent.mkdir(parents=True, exist_ok=True)
        colab_cmd(
            f'colab download -s {SESSION_NAME} "/content/p06/{rel_final}" "{win_to_wsl(local_final)}"',
            timeout=120,
        )
        local_tlog = REPO_ROOT / "results" / "test_access.log"
        colab_cmd(
            f'colab download -s {SESSION_NAME} "/content/p06/results/test_access.log" "{win_to_wsl(local_tlog)}"',
            timeout=60,
        )

    if download_ckpt:
        rel_ckpt = f"checkpoints/{result_tag}/{result_tag}_seed{seed}_best.pt"
        local_ckpt = REPO_ROOT / rel_ckpt
        local_ckpt.parent.mkdir(parents=True, exist_ok=True)
        colab_cmd(
            f'colab download -s {SESSION_NAME} "/content/p06/{rel_ckpt}" "{win_to_wsl(local_ckpt)}"',
            timeout=240,
        )

    data = json.loads(local_json.read_text(encoding="utf-8"))
    val_f1 = data["val_metrics"]["macro_f1"]
    gpu = data.get("runtime", {}).get("gpu_name", "unknown")
    append_run_log(f"| {ts} | {result_tag} | {seed} | {domain} | OK | {val_f1:.4f} | {gpu} | {dur} | sec/ep={data.get('runtime', {}).get('sec_per_epoch_mean', 'n/a')} |")
    print(f"[colab_manager] DONE {result_tag} seed={seed} -> val_macro_f1={val_f1:.4f} ({gpu}, {dur}s)", flush=True)
    return data


def download_embeddings_cache() -> None:
    """Download all extracted embedding .npz files from Colab to local cache/embeddings/."""
    local_cache = REPO_ROOT / "cache" / "embeddings"
    local_cache.mkdir(parents=True, exist_ok=True)
    rc, out, _ = colab_exec(
        "import glob\nprint('\\n'.join(sorted(glob.glob('/content/p06/cache/embeddings/*.npz'))))\n",
        exec_timeout=60,
    )
    for line in out.splitlines():
        line = line.strip()
        if line.endswith(".npz"):
            fname = Path(line).name
            dest = local_cache / fname
            if not dest.is_file():
                colab_cmd(f'colab download -s {SESSION_NAME} "{line}" "{win_to_wsl(dest)}"', timeout=180)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU Session & Batch Runner")
    parser.add_argument("--action", choices=["ensure", "bootstrap", "stop", "sessions"], required=True)
    args = parser.parse_args()
    if args.action == "ensure":
        ensure_session()
    elif args.action == "bootstrap":
        ensure_session()
        bootstrap_remote()
    elif args.action == "stop":
        stop_session()
    elif args.action == "sessions":
        rc, out, err = colab_cmd("colab sessions", timeout=30)
        print(out or err)


if __name__ == "__main__":
    main()
