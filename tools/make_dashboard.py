"""Sinh deploy/grafana/dashboards/mie.json (khối 7). uv run python -m tools.make_dashboard

Ba hàng: tải (request, hàng đợi, batch, KV, preempt, 429), độ trễ (TTFT/TPOT/queue/step p50-p99),
GPU (nhiệt, xung, công suất, VRAM). Sinh bằng code để diff được và không phải kéo thả lại.
"""

import json
from pathlib import Path

PANELS = [
    ("Tải", [
        ("Request/s theo mã HTTP", ["sum by (code) (rate(mie_requests_total[30s]))"], "reqps"),
        ("Hàng đợi và batch", ["mie_queue_waiting", "mie_batch_running"], "short"),
        ("KV block đang dùng / tổng", ["mie_kv_blocks_used", "mie_kv_blocks_total"], "short"),
        ("Token đầu ra/s", ["rate(mie_output_tokens_total[30s])"], "short"),
        ("Preempt/s và 429/s", ["rate(mie_preemptions_total[1m])",
                                "sum(rate(mie_rejected_total[1m]))"], "short"),
        ("Batch trung bình mỗi bước", [("rate(mie_step_batch_size_sum[30s]) / "
                                       "rate(mie_step_batch_size_count[30s])")], "short"),
    ]),
    ("Độ trễ", [
        ("TTFT p50 / p99", [f"histogram_quantile({q}, sum by (le) (rate(mie_ttft_seconds_bucket[1m])))"
                            for q in (0.5, 0.99)], "s"),
        ("TPOT p50 / p99", [f"histogram_quantile({q}, sum by (le) (rate(mie_tpot_seconds_bucket[1m])))"
                            for q in (0.5, 0.99)], "s"),
        ("Queue time p50 / p99", [f"histogram_quantile({q}, sum by (le) "
                                  f"(rate(mie_queue_seconds_bucket[1m])))" for q in (0.5, 0.99)], "s"),
        ("Thời gian một bước p50 / p99", [f"histogram_quantile({q}, sum by (le) "
                                         f"(rate(mie_step_seconds_bucket[1m])))"
                                         for q in (0.5, 0.99)], "s"),
    ]),
    ("GPU", [
        ("Nhiệt độ (°C)", ["mie_gpu_temperature_celsius", "nvidia_smi_temperature_gpu"], "celsius"),
        ("Xung SM / bộ nhớ (MHz)", ["mie_gpu_sm_clock_mhz", "mie_gpu_mem_clock_mhz"], "short"),
        ("Công suất (W)", ["mie_gpu_power_watts", "nvidia_smi_power_draw_watts"], "watt"),
        ("VRAM (MiB) và GPU bận %", ["mie_gpu_memory_used_mib", "mie_gpu_utilization_percent"],
         "short"),
    ]),
]


def _legend(e: str) -> str:
    if "by (code)" in e:
        return "{{code}}"
    if e.startswith("histogram_quantile("):
        return "p" + e[len("histogram_quantile("):].split(",")[0]
    return e


def main():
    panels, pid, y = [], 1, 0
    for row, items in PANELS:
        panels.append({"type": "row", "title": row, "id": pid, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}})
        pid += 1
        y += 1
        for i, (title, exprs, unit) in enumerate(items):
            panels.append({
                "type": "timeseries", "title": title, "id": pid,
                "datasource": {"type": "prometheus", "uid": "prom"},
                "gridPos": {"x": (i % 3) * 8, "y": y + (i // 3) * 8, "w": 8, "h": 8},
                "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
                "targets": [{"refId": chr(65 + j), "expr": e, "legendFormat": _legend(e)}
                            for j, e in enumerate(exprs)]})
            pid += 1
        y += ((len(items) + 2) // 3) * 8
    dash = {"title": "Mini Inference Engine", "uid": "mie", "schemaVersion": 39, "refresh": "5s",
            "time": {"from": "now-15m", "to": "now"}, "panels": panels,
            "links": [{"title": "Jaeger (trace từng request)", "url": "http://127.0.0.1:16686",
                       "type": "link", "targetBlank": True}]}
    out = Path("deploy/grafana/dashboards/mie.json")
    out.write_text(json.dumps(dash, indent=1, ensure_ascii=False))
    print(out, len(panels), "panel")


if __name__ == "__main__":
    main()
