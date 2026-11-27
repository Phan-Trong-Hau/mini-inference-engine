"""GEMV lượng tử (khối 13): fp16 vs INT8 vs INT4 theo shape và batch.

uv run python -m bench.bench_qgemv     → results/qgemv.json

Hai cách tính băng thông:
- **thật**: byte thật sự đọc (trọng số nén + scale/zero + x + y) / thời gian → % trần DRAM 188,5.
  Cho biết kernel còn bị chặn bởi bộ nhớ hay đã thành chặn bởi lệnh (giải nén).
- **hiệu dụng**: byte của trọng số fp16 GỐC (2·N·K) / thời gian. Lớn hơn 188,5 GB/s nghĩa là
  nhanh hơn mọi kernel fp16 có thể đạt (weeks/Q3.md tuần 27 buổi 4).
Chống L2 như bench_gemv: xoay vòng ≥ 16 MiB bản sao trọng số.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bench.bench_gemv import DRAM, timeit
from bench.env import env_info, gpu_snapshot
from engine import ops
from quant.pack import QWeight

SHAPES = {"0.5B q/o": (896, 896), "0.5B qkv": (1152, 896), "0.5B gate_up": (9728, 896),
          "0.5B down": (896, 4864), "0.5B lm_head": (151936, 896),
          "3B qkv": (2560, 2048), "3B gate_up": (22016, 2048), "3B down": (2048, 11008)}


def main() -> None:
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "dram_ceiling_GBps": DRAM, "rows": []}
    for name, (n, k) in SHAPES.items():
        copies = max(1, (16 << 20) // (n * k // 2))  # ≥16 MiB tính theo bản INT4 nhỏ nhất
        copies = min(copies, max(1, (600 << 20) // (n * k * 2)))  # nhưng fp16 ≤ 600 MiB
        ws = [torch.randn(n, k, device="cuda", dtype=torch.float16) / k ** 0.5
              for _ in range(copies)]
        q8 = [QWeight.from_float(w, 8) for w in ws]
        q4 = [QWeight.from_float(w, 4) for w in ws]
        for m in (1, 2, 4, 8):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            io = (m * k + m * n) * 2
            var = {
                "fp16_gemv_v3": ([lambda w=w, x=x: ops.gemv(x, w, None, 3) for w in ws],
                                 2 * n * k),
                "int8_fp16x": ([lambda q=q, x=x: ops.qgemv_int8(x, q.q, q.s, None, 0) for q in q8],
                               q8[0].nbytes()),
                "int8_rows4": ([lambda q=q, x=x: ops.qgemv_int8(x, q.q, q.s, None, 2) for q in q8],
                               q8[0].nbytes()),
                "int8_dp4a": ([lambda q=q, x=x: ops.qgemv_int8(x, q.q, q.s, None, 1) for q in q8],
                              q8[0].nbytes()),
                "int4_fp32": ([lambda q=q, x=x: ops.qgemv_int4(x, q.q, q.sz, None, 128, 0)
                               for q in q4], q4[0].nbytes()),
                "int4_hfma2": ([lambda q=q, x=x: ops.qgemv_int4(x, q.q, q.sz, None, 128, 1)
                                for q in q4], q4[0].nbytes()),
                "int4_rows4_fp32": ([lambda q=q, x=x: ops.qgemv_int4(x, q.q, q.sz, None, 128, 2)
                                     for q in q4], q4[0].nbytes()),
                "int4_rows4_hfma2": ([lambda q=q, x=x: ops.qgemv_int4(x, q.q, q.sz, None, 128, 3)
                                      for q in q4], q4[0].nbytes()),
            }
            for vname, (fns, wbytes) in var.items():
                us = timeit(fns)
                t = us[0] * 1e-6
                real = (wbytes + io) / t / 1e9
                eff = 2 * n * k / t / 1e9
                res["rows"].append({"layer": name, "N": n, "K": k, "M": m, "variant": vname,
                                    "us": us, "GBps_real": round(real, 1),
                                    "pct_dram": round(100 * real / DRAM, 1),
                                    "GBps_effective_fp16": round(eff, 1)})
        del ws, q8, q4
        torch.cuda.empty_cache()
    # giải nén cả ma trận (đường prefill) — 3B gate_up
    n, k = SHAPES["3B gate_up"]
    q = QWeight.from_float(torch.randn(n, k, device="cuda", dtype=torch.float16) / k ** 0.5, 4)
    us = timeit([lambda: ops.dequant_int4(q.q, q.sz, 128)])
    res["dequant_int4_3B_gate_up_us"] = us
    res["dequant_int4_GBps_rw"] = round((q.nbytes() + 2 * n * k) / (us[0] * 1e-6) / 1e9, 1)
    res["gpu_after"] = gpu_snapshot()
    Path("results/qgemv.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res["rows"]:
        print(f"{r['layer']:>13} M={r['M']} {r['variant']:>13} {r['us'][0]:>9.2f} µs "
              f"thật {r['GBps_real']:>6.1f} GB/s ({r['pct_dram']:>5.1f}%)  "
              f"hiệu dụng {r['GBps_effective_fp16']:>6.1f}")
    print("dequant 3B gate_up", us, res["dequant_int4_GBps_rw"], "GB/s")
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
