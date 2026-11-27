"""Bảng % trần roofline của mọi kernel tự viết (cổng Q2, tuần 26 buổi 2).

uv run python -m tools.roofline_table     → in bảng Markdown (đưa vào docs/notes/cong-q2.md)

Đọc kết quả đã đo trong results/ (không đo lại). Trần: DRAM 188,5 GB/s cho kernel băng thông,
FFMA 3 156 GFLOP/s cho kernel tính (khối 2). Mỗi kernel: shape đại diện của engine + shape lớn nhất.
"""

import json
from pathlib import Path

R = Path("results")


def load(n):
    return json.loads((R / n).read_text())


def main():
    out = ["| Kernel | Shape | Thời gian | Đạt | % trần | Giới hạn bởi |", "|---|---|---|---|---|---|"]
    k4 = load("kernels_block4.json")["rows"]
    for r in k4:
        if r["kernel"] in ("reduce_v4", "rmsnorm_cuda", "softmax_cuda_3pass"):
            out.append(f"| {r['kernel']} | {r['shape']} | {r['us'][0]:.1f} µs | {r['GBps']} GB/s | "
                       f"{r['pct_dram']}% DRAM | {'độ trễ/launch' if r['us'][0] < 30 else 'băng thông'} |")
    for r in load("gemv.json")["rows"]:
        if r["variant"] == "gemv_v3" and r["M"] in (1, 8):
            out.append(f"| gemv_v3 {r['layer']} | M={r['M']} | {r['us'][0]:.1f} µs | {r['GBps']} GB/s | "
                       f"{r['pct_dram']}% DRAM | {'băng thông' if r['M'] == 1 else 'lệnh (issue)'} |")
    for r in load("gemm.json")["rows"]:
        if r["variant"] in ("gemm_v3", "gemm_v5") and r["M"] in (128, 2048) and r["layer"] in (
                "gate/up", "q/o_proj"):
            out.append(f"| {r['variant']} {r['layer']} | M={r['M']} | {r['us'][0]:.0f} µs | "
                       f"{r['GFLOPs']:.0f} GFLOP/s | {r['pct_fp32']}% FFMA | tính / lưới |")
    for r in load("attn.json")["rows"]:
        if r["variant"] != "ours":
            continue
        if r["kind"] == "prefill" and r["n"] in (512, 4096):
            out.append(f"| attn_prefill | n={r['n']} | {r['us'][0]:.0f} µs | {r['GFLOPs']:.0f} GFLOP/s | "
                       f"{round(100 * r['GFLOPs'] / 3156, 1)}% FFMA | shared memory |")
        if r["kind"] == "decode" and (r["B"], r["ctx"]) in ((1, 256), (1, 4096), (32, 4096)):
            out.append(f"| attn_decode | B={r['B']} ctx={r['ctx']} | {r['us'][0]:.1f} µs | "
                       f"{r['GBps']} GB/s | {r['pct_dram']}% DRAM | "
                       f"{'độ trễ' if r['ctx'] <= 256 else 'shared/lệnh'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
