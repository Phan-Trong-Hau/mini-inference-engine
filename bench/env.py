"""Thông tin môi trường đo: GPU (nhiệt, xung, công suất), commit, phiên bản. Dùng chung mọi bench."""

from __future__ import annotations

import platform
import subprocess

FIELDS = ["name", "temperature.gpu", "clocks.sm", "clocks.mem", "clocks.max.sm", "power.draw",
          "memory.used", "memory.total", "pstate", "clocks_throttle_reasons.active"]


def gpu_snapshot() -> dict:
    """Ảnh chụp trạng thái GPU từ nvidia-smi; ghi trước và sau mỗi lần đo."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
            text=True).strip().splitlines()[0]
        return dict(zip(FIELDS, (v.strip() for v in out.split(","))))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def gpu_processes() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], text=True).strip()
    except Exception as e:  # noqa: BLE001
        return f"n/a ({e})"


def commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], check=False).returncode != 0
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def env_info() -> dict:
    import torch

    return {"commit": commit(), "host": platform.node(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "gpu_procs": gpu_processes()}
