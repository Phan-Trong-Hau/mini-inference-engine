"""Tiêm lỗi vào server thật (khối 22, tuần 47 buổi 3).

uv run python -m tools.fault_inject            # → results/fault_inject.json

Tự khởi động `python -m server` (max_model_len mặc định 4 096) và chạy:
  1. prompt dài hơn max_model_len               → phải là 400/413 ngay, không chạm GPU
  2. "gần OOM": 64 prompt ~3 300 token đồng thời → cần nhiều KV hơn pool → preempt, không sập,
     mọi request xong, sau đó block KV về 0
  3. client chậm: 4 client đọc 1 dòng SSE mỗi 0,5 s cùng 8 client bình thường (đối chứng: 12
     client bình thường) → TPOT của client
     bình thường không bị kéo theo (engine không chờ client đọc)
  4. SIGKILL server giữa stream → client thấy stream cụt (không có [DONE]); khởi động lại sạch
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

URL = "http://127.0.0.1:8400"
N_OOM = 64  # 64 × ~3 700 token ≈ 237k token > pool 11 028 block × 16 = 176k
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def start() -> subprocess.Popen:
    log = open("results/raw/fault_inject.server.log", "a")  # noqa: SIM115
    return subprocess.Popen([sys.executable, "-m", "server", "--port", "8400"], stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(p: subprocess.Popen) -> float:
    t0 = time.time()
    while time.time() - t0 < 300:
        if p.poll() is not None:
            raise RuntimeError("server thoát")
        try:
            if httpx.get(URL + "/health", timeout=2).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError


def metric(name: str) -> float | None:
    for line in httpx.get(URL + "/metrics", timeout=5).text.splitlines():
        if line.startswith((name + " ", name + "{")):
            return float(line.rsplit(" ", 1)[1])
    return None


def body(text: str, mt: int) -> dict:
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": mt,
            "stream": True, "ignore_eos": True, "temperature": 0}


def has_content(line: str) -> bool:
    """Chunk có nội dung thật (chunk đầu mang role với content rỗng — không tính)."""
    ch = json.loads(line[6:])["choices"]
    return bool(ch and ch[0]["delta"].get("content"))


async def stream(c, text, mt, delay=0.0):
    t, done, status = [], False, None
    s = time.perf_counter()
    try:
        async with c.stream("POST", URL + "/v1/chat/completions", json=body(text, mt),
                            timeout=900) as r:
            status = r.status_code
            if status != 200:
                await r.aread()
                return {"status": status}
            async for line in r.aiter_lines():
                if line == "data: [DONE]":
                    done = True
                elif line.startswith("data: {") and has_content(line):
                    t.append(time.perf_counter() - s)
                    if delay:
                        await asyncio.sleep(delay)
    except httpx.HTTPError as e:
        return {"status": status, "error": type(e).__name__, "tokens": len(t), "done": done}
    tpot = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else None
    return {"status": status, "tokens": len(t), "done": done, "tpot": tpot,
            "ttft": t[0] if t else None}


async def scenario_long(c):
    text = "word " * 9000  # ≈ 9 000 token > 4 096
    r = await c.post(URL + "/v1/chat/completions", json={**body(text, 16), "stream": False},
                     timeout=60)
    return {"status": r.status_code, "body_head": r.text[:160]}


async def scenario_near_oom(c):
    pre = metric("mie_preemptions_total") or 0
    text = "Summarize this. " + "The quick brown fox jumps over the lazy dog. " * 330
    t0 = time.time()
    rs = await asyncio.gather(*(stream(c, text + f" #{i}", 200) for i in range(N_OOM)))
    await asyncio.sleep(1)
    return {"n": N_OOM, "completed": sum(1 for r in rs if r.get("done")),
            "statuses": sorted({r.get("status") for r in rs}),
            "rejected_429": sum(1 for r in rs if r.get("status") == 429),
            "preemptions": (metric("mie_preemptions_total") or 0) - pre,
            "seconds": time.time() - t0, "kv_used_after": metric("mie_kv_blocks_used"),
            "kv_total": metric("mie_kv_blocks_total")}


async def scenario_slow_clients(c):
    # đối chứng: 12 chuỗi bình thường (cùng kích thước batch với 8 thường + 4 chậm)
    base = await asyncio.gather(*(stream(c, f"Explain topic {i} in detail.", 128)
                                  for i in range(12)))
    mixed = await asyncio.gather(*(stream(c, f"Explain topic {i} in detail.", 128)
                                   for i in range(8)),
                                 *(stream(c, f"Slow reader {i}.", 64, delay=0.5)
                                   for i in range(4)))
    await asyncio.sleep(1)

    def med(rs):
        return float(np.median([r["tpot"] for r in rs if r.get("tpot")]))
    return {"normal_tpot_ms_12_normal": med(base) * 1e3, "normal_tpot_ms_with_slow": med(mixed[:8]) * 1e3,
            "slow_completed": sum(1 for r in mixed[8:] if r.get("done")),
            "kv_used_after": metric("mie_kv_blocks_used")}


async def scenario_kill(c, proc):
    task = asyncio.create_task(stream(c, "Write a long story.", 2000))
    await asyncio.sleep(3)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    r = await task
    return {"client_saw": r}


async def main_async() -> dict:
    out = {}
    proc = start()
    out["startup_s"] = wait_ready(proc)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=128)) as c:
        out["long_prompt"] = await scenario_long(c)
        out["near_oom"] = await scenario_near_oom(c)
        out["slow_clients"] = await scenario_slow_clients(c)
        out["server_alive_before_kill"] = proc.poll() is None
        out["kill_mid_stream"] = await scenario_kill(c, proc)
    proc = start()
    try:
        out["restart_s"] = wait_ready(proc)
        async with httpx.AsyncClient() as c:
            out["after_restart"] = await stream(c, "Hello", 16)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(60)
    return out


def main() -> None:
    Path("results/raw").mkdir(parents=True, exist_ok=True)
    out = asyncio.run(main_async())
    Path("results/fault_inject.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
