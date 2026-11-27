"""Chạy toàn bộ microbenchmark trong csrc/bench, gom thành results/roofline.json và vẽ roofline.

make -C csrc && uv run python -m bench.roofline

Trần dùng về sau (BENCHMARK.md): băng thông DRAM = read_GBps ở 1 GB; FLOPS = fp32/fp16x2 đo được.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from bench.env import env_info, gpu_snapshot

BIN = Path("build/bench")
OUT = Path("results/roofline.json")
PLOT = Path("docs/notes/roofline.png")


def run(name: str) -> dict:
    out = subprocess.check_output([str(BIN / name)], text=True)
    return json.loads(out)


def decode_points(dram_gbps: float) -> list[dict]:
    """Decode Qwen2.5-0.5B fp16, ngữ cảnh 512: cường độ số học theo batch B.

    Mỗi bước đọc trọng số một lần (988 MB) + KV của B chuỗi; FLOP tỉ lệ B.
    """
    w_bytes, flop_tok, kv_tok = 987_922_432, 987_922_432 + 44_040_192, 12_288 * 512
    pts = []
    for b in (1, 4, 16, 64):
        byts = w_bytes + b * kv_tok
        flop = b * flop_tok
        pts.append({"batch": b, "intensity": flop / byts,
                    "min_step_ms": 1e3 * byts / (dram_gbps * 1e9)})
    return pts


def plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    bw = res["ceilings"]["dram_GBps"]
    l2 = res["ceilings"]["l2_GBps"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.logspace(-1, 3, 400)
    for name, peak, ls in (("fp32 FMA", res["ceilings"]["fp32_GFLOPS"], "-"),
                           ("fp16 half2", res["ceilings"]["fp16x2_GFLOPS"], "--")):
        ax.plot(x, np.minimum(peak, bw * x), ls, label=f"DRAM {bw:.0f} GB/s, {name} {peak:.0f}")
    ax.plot(x, np.minimum(res["ceilings"]["fp32_GFLOPS"], l2 * x), ":", label=f"L2 {l2:.0f} GB/s")
    for p in res["decode_qwen05b_ctx512"]:
        y = min(res["ceilings"]["fp32_GFLOPS"], bw * p["intensity"])
        ax.plot(p["intensity"], y, "o")
        ax.annotate(f"decode B={p['batch']}", (p["intensity"], y), textcoords="offset points",
                    xytext=(5, -12), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cường độ số học (FLOP/byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Roofline đo được: GTX 1650 (sm_75)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=120)


def main() -> None:
    before = gpu_snapshot()
    res = {"env": env_info(), "gpu_before": before, "device": run("device_query")}
    for name in ("bandwidth", "latency", "shared_bw", "flops", "vector_add"):
        print(f"chạy {name} …", flush=True)
        res[name] = run(name)
    res["gpu_after"] = gpu_snapshot()
    bw = res["bandwidth"]
    dram = next(r for r in bw["rows"] if r["bytes"] == 1 << 30)["read_GBps"][0]
    l2 = max(r["ldcg_L2_GBps"][0] for r in bw["reread_in_one_launch"] if r["bytes"] <= 1 << 20)
    shared = max(r["GBps_useful"] for r in res["shared_bw"]["rows"])
    lat = {r["working_set_bytes"]: r for r in res["latency"]["rows"]}
    d = res["device"]
    theo_bw = 2 * d["mem_clock_max_khz"] * 1e3 * d["mem_bus_width_bits"] / 8 / 1e9
    res["ceilings"] = {
        "dram_GBps": dram, "dram_copy_GBps": next(
            r for r in bw["rows"] if r["bytes"] == 1 << 30)["copy_GBps"][0],
        "dram_theory_GBps": round(theo_bw, 1), "dram_pct_of_theory": round(100 * dram / theo_bw, 1),
        "l2_GBps": l2, "shared_GBps": shared,
        "fp32_GFLOPS": res["flops"]["fp32_GFLOPS"][0],
        "fp16x2_GFLOPS": res["flops"]["fp16x2_GFLOPS"][0],
        "latency_cycles": {"L1": lat[16384]["ld_cycles"], "L2": lat[262144]["ldcg_cycles"],
                           "DRAM": lat[256 << 20]["ldcg_cycles"]},
    }
    res["ceilings"]["ridge_fp32_flop_per_byte"] = round(res["ceilings"]["fp32_GFLOPS"] / dram, 1)
    res["ceilings"]["ridge_fp16x2_flop_per_byte"] = round(
        res["ceilings"]["fp16x2_GFLOPS"] / dram, 1)
    res["decode_qwen05b_ctx512"] = decode_points(dram)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    plot(res)
    print(json.dumps(res["ceilings"], indent=2, ensure_ascii=False))
    print(json.dumps(res["decode_qwen05b_ctx512"], indent=2))
    print("trước:", before, "\nsau:", res["gpu_after"])


if __name__ == "__main__":
    main()
