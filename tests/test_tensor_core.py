"""Khối 19: WMMA và mma.sync chạy ĐÚNG trên sm_75 (dù chậm) — biên dịch + chạy microbenchmark."""
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NVCC = Path("/usr/local/cuda-13.2/bin/nvcc")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not NVCC.exists(), reason="cần GPU + nvcc")


def test_wmma_mma_gemm_correct():
    subprocess.run(["make", "-C", str(ROOT / "csrc"), "../build/bench/tensor_core"],
                   check=True, capture_output=True)
    out = subprocess.run([str(ROOT / "build/bench/tensor_core")], capture_output=True,
                         text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "KIEM DUNG: OK" in out.stdout
    gemm = [ln for ln in out.stdout.splitlines() if ln.startswith("GEMM")]
    assert len(gemm) == 3 and all("sai 0/" in ln for ln in gemm)


def test_sass_has_hmma():
    """mma.sync/WMMA biên dịch thành HMMA.1688 thật (không phải giả lập bằng HFMA2)."""
    cuobjdump = shutil.which("cuobjdump") or str(NVCC.parent / "cuobjdump")
    sass = subprocess.run([cuobjdump, "-sass", str(ROOT / "build/bench/tensor_core")],
                          capture_output=True, text=True, check=True).stdout
    assert "HMMA.1688.F32" in sass and "LDSM.16.M88.4" in sass
