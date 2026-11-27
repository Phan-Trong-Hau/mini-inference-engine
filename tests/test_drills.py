"""Khối 24: khung chấm bài luyện phải đúng — đáp án qua, bản khởi đầu (TODO) trượt."""
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NVCC = Path("/usr/local/cuda-13.2/bin/nvcc")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not NVCC.exists(), reason="cần GPU + nvcc")


@pytest.mark.parametrize("drill", ["01", "02", "03", "04"])
def test_solution_passes_and_starter_fails(drill):
    for sol in (True, False):
        cmd = ["make", "-s", "-C", str(ROOT / "drills"), drill] + (["SOL=1"] if sol else [])
        subprocess.run(cmd, check=True, capture_output=True)
        exe = ROOT / "build/drills" / (drill + ("_sol" if sol else ""))
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300, check=False)
        if sol:
            assert r.returncode == 0, r.stdout
            assert "SAI" not in r.stdout
        else:
            assert r.returncode != 0  # khung không cho bản rỗng qua
