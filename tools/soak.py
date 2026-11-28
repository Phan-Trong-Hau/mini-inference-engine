"""Soak test (khối 22, tuần 47): server chạy lâu dưới tải open-loop, lấy mẫu mỗi phút.

uv run python -m tools.soak --hours 8 --rate 1.0 --out results/soak/soak-8h.jsonl

Tự khởi động `python -m server` (trừ khi --url), bắn tải Poisson trộn:
  80% chat ngắn (32–128 token ra), 10% prompt dài (~1 500 token), 10% client bỏ đi giữa stream.
Mỗi phút ghi một dòng JSONL: thời điểm, VRAM (nvidia-smi), RSS tiến trình server (/proc), nhiệt độ,
xung nhịp, lý do throttle, block KV đang dùng (/metrics), số request ok/lỗi/429/huỷ, TTFT/TPOT
p50/p99 của phút đó. Dòng `"event"` ghi khi server chết hoặc mất kết nối — soak KHÔNG tự khởi
động lại server: chết là kết quả. Kiểm "bộ nhớ phẳng" bằng `--summarize`.

Laptop ngủ giữa chừng → khoảng trống thời gian giữa hai mẫu > 120 s: `--summarize` báo ra.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from bench.env import gpu_snapshot
from bench.loadgen import TOPICS

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def has_content(line: str) -> bool:
    """Chunk có nội dung thật (chunk đầu mang role với content rỗng — không tính)."""
    ch = json.loads(line[6:])["choices"]
    return bool(ch and ch[0]["delta"].get("content"))


async def metric(c: httpx.AsyncClient, url: str, name: str) -> float | None:
    try:
        r = await c.get(url + "/metrics", timeout=5)
        for line in r.text.splitlines():
            if line.startswith((name + " ", name + "{")):
                return float(line.rsplit(" ", 1)[1])
    except (httpx.HTTPError, ValueError):
        return None
    return None


class Window:
    def __init__(self):
        self.ok = self.err = self.r429 = self.aborted = 0
        self.ttft: list[float] = []
        self.tpot: list[float] = []
        self.errors: dict[str, int] = {}


async def one(c, url, kind, rng, win_ref):
    long = kind == "long"
    words = 400 if long else int(rng.integers(5, 60))
    text = f"Write about {TOPICS[int(rng.integers(len(TOPICS)))]}. " + " ".join(
        ["Please be detailed and precise."] * (words // 3))
    mt = int(rng.integers(32, 129))
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": mt,
            "stream": True, "ignore_eos": True, "temperature": 0.7}
    sent = time.perf_counter()
    times = []
    try:
        async with c.stream("POST", url + "/v1/chat/completions", json=body, timeout=300) as r:
            if r.status_code == 429:
                win_ref[0].r429 += 1
                return
            if r.status_code != 200:
                win_ref[0].err += 1
                k = f"http_{r.status_code}"
                win_ref[0].errors[k] = win_ref[0].errors.get(k, 0) + 1
                return
            async for line in r.aiter_lines():
                if line.startswith("data: {") and has_content(line):
                    times.append(time.perf_counter())
                    if kind == "abort" and len(times) >= 5:
                        win_ref[0].aborted += 1
                        return  # đóng kết nối giữa stream: server phải huỷ và trả block
    except httpx.HTTPError as e:
        win_ref[0].err += 1
        k = type(e).__name__
        win_ref[0].errors[k] = win_ref[0].errors.get(k, 0) + 1
        return
    w = win_ref[0]
    if times:
        w.ok += 1
        w.ttft.append(times[0] - sent)
        if len(times) > 1:
            w.tpot.append((times[-1] - times[0]) / (len(times) - 1))


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def start_server(a, out: Path):
    log = open(out.with_suffix(".server.log"), "w")  # noqa: SIM115 - sống suốt soak
    return subprocess.Popen([sys.executable, "-m", "server", "--port", str(a.port)],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


async def run(a, proc) -> None:
    out = Path(a.out)
    url = a.url or f"http://127.0.0.1:{a.port}"
    rng = np.random.default_rng(a.seed)
    win_ref = [Window()]
    tasks: set[asyncio.Task] = set()
    deadline = time.time() + a.hours * 3600
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=512)) as c:
        for _ in range(600):  # chờ server sẵn sàng
            try:
                if (await c.get(url + "/health", timeout=2)).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        spid = proc.pid if proc else None  # python -m server trực tiếp (không qua uv)
        t_next_sample = time.time() + a.sample_s
        t_next_req = time.time()
        with out.open("a") as f:  # noqa: ASYNC230 - một dòng mỗi phút, không đáng kể
            f.write(json.dumps({"event": "start", "t": time.time(), "rate": a.rate,
                                "hours": a.hours, "server_pid": spid}) + "\n")
            while time.time() < deadline:
                now = time.time()
                if now >= t_next_req:
                    u = rng.random()
                    kind = "long" if u < 0.1 else "abort" if u < 0.2 else "chat"
                    t = asyncio.create_task(one(c, url, kind, rng, win_ref))
                    tasks.add(t)
                    t.add_done_callback(tasks.discard)
                    t_next_req += rng.exponential(1.0 / a.rate)
                if now >= t_next_sample:
                    w, win_ref[0] = win_ref[0], Window()
                    g = gpu_snapshot()
                    row = {"t": now, "elapsed_h": (now - deadline) / 3600 + a.hours,
                           "vram_mib": g.get("memory.used"), "temp_c": g.get("temperature.gpu"),
                           "sm_mhz": g.get("clocks.sm"), "power_w": g.get("power.draw"),
                           "throttle": g.get("clocks_throttle_reasons.active"),
                           "rss_mib": rss_mib(spid) if spid else None,
                           "kv_used": await metric(c, url, "mie_kv_blocks_used"),
                           "running": await metric(c, url, "mie_batch_running"),
                           "inflight": len(tasks), "ok": w.ok, "err": w.err, "r429": w.r429,
                           "aborted": w.aborted, "errors": w.errors,
                           "ttft_p50": pct(w.ttft, 50), "ttft_p99": pct(w.ttft, 99),
                           "tpot_p50": pct(w.tpot, 50), "tpot_p99": pct(w.tpot, 99)}
                    if proc and proc.poll() is not None:
                        row["event"] = f"server_exited_{proc.returncode}"
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if proc and proc.poll() is not None:
                        break
                    t_next_sample += a.sample_s
                await asyncio.sleep(min(t_next_req, t_next_sample) - time.time()
                                    if min(t_next_req, t_next_sample) > time.time() else 0)
            f.write(json.dumps({"event": "end", "t": time.time()}) + "\n")
        for t in list(tasks):
            t.cancel()


def summarize(path: str) -> dict:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    s = [r for r in rows if "vram_mib" in r]
    if not s:
        return {"samples": 0}
    t = [r["t"] for r in s]
    gaps = [(t[i - 1], t[i] - t[i - 1]) for i in range(1, len(t)) if t[i] - t[i - 1] > 120]

    def series(k):
        return [float(r[k]) for r in s if r.get(k) not in (None, "", "[N/A]")]

    def half_delta(xs):  # trung vị nửa sau − nửa đầu (bỏ 10% đầu: khởi động/ấm cache)
        xs = xs[len(xs) // 10:]
        h = len(xs) // 2
        return float(np.median(xs[h:]) - np.median(xs[:h])) if h else None

    vram, rss, kv = series("vram_mib"), series("rss_mib"), series("kv_used")
    return {"samples": len(s), "hours": (t[-1] - t[0]) / 3600, "gaps_over_120s": gaps,
            "events": [r for r in rows if "event" in r and r["event"] not in ("start", "end")],
            "vram_mib": {"min": min(vram), "max": max(vram), "half_delta": half_delta(vram)},
            "rss_mib": {"min": min(rss), "max": max(rss), "half_delta": half_delta(rss)}
            if rss else None,
            "kv_used_max": max(kv) if kv else None,
            "kv_used_at_idle_end": kv[-1] if kv else None,
            "requests": {k: sum(r[k] for r in s) for k in ("ok", "err", "r429", "aborted")},
            "ttft_p99_median_over_minutes": float(np.median(series("ttft_p99")))
            if series("ttft_p99") else None,
            "temp_c": {"min": min(series("temp_c")), "max": max(series("temp_c"))},
            "sm_mhz": {"min": min(series("sm_mhz")), "max": max(series("sm_mhz"))}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--sample-s", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--url", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/soak/soak.jsonl")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        print(json.dumps(summarize(a.summarize), indent=1, ensure_ascii=False))
        return
    random.seed(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = None if a.url else start_server(a, out)
    try:
        asyncio.run(run(a, proc))
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(60)
    s = summarize(a.out)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps(s, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
