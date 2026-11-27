"""So sánh công bằng với llama.cpp / Ollama / vLLM (khối 20) — cùng model, cùng bộ tải open-loop.

uv run python -m bench.compare_engines --engines ours,llamacpp,llamacpp-np16,ollama,ollama-np16,vllm

Mỗi engine: khởi động server riêng (GPU chỉ một tiến trình tại một thời điểm), chờ sẵn sàng, chạy
`bench.http_load` ở các mức tải trong LOADS, rồi tắt. Kết quả: results/http-*-cmp-<engine>.json
và results/compare_engines.json (bảng tóm tắt).

Bên ngoài repo (không commit, chỉ để so sánh — xem ADR-0009 và docs/notes/so-sanh-engine.md):
  --llama-bin   ~/scratch-q4/llama.cpp/build/bin/llama-server (build từ nguồn, commit 4c73444)
  --gguf        ~/scratch-q4/qwen2.5-0.5b-f16.gguf (convert_hf_to_gguf.py --outtype f16 từ cùng
                snapshot HF mà engine của mình dùng)
  --vllm        ~/scratch-q4/vllm/.venv/bin/vllm (vLLM 0.34.0)
  Ollama 0.40.16: một `ollama serve` riêng của người dùng ở cổng 11500 (cấu hình mặc định, KHÔNG phải
  service hệ thống vốn đặt NUM_PARALLEL=1, KV q8_0), model tạo bằng
  `OLLAMA_HOST=127.0.0.1:11500 ollama create mie-qwen05-f16 -f Modelfile` (Modelfile: FROM <gguf f16>).

Tham số "mặc định" vs "đã chỉnh" được ghi rõ trong ENGINES: engine của mình chạy đúng cấu hình
mặc định của nó (max_batch 32); bản "-np16" của llama.cpp/Ollama là bản đã chỉnh cho công bằng
(mặc định của chúng phục vụ ít chuỗi song song hơn).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

HOME = Path.home()
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LOADS = [  # (rate req/s, n, seed): thấp (≈ một luồng), chuẩn, quá tải
    (0.5, 16, 0),
    (4.0, 64, 0),
    (8.0, 96, 1),
]


def engines(a) -> dict[str, dict]:
    snap = next((HOME / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots")
                .iterdir())
    return {
        "ours": {"cmd": ["uv", "run", "python", "-m", "server", "--port", "8000"],
                 "url": "http://127.0.0.1:8000", "model": MODEL,
                 "note": "mặc định: fp16, max_batch 32, kernel tự viết, CUDA Graph"},
        "llamacpp": {"cmd": [a.llama_bin, "-m", a.gguf, "-ngl", "99", "--port", "8200"],
                     "url": "http://127.0.0.1:8200", "model": MODEL,
                     "note": "mặc định của llama-server (-np tự chọn, ctx từ model, fa auto)"},
        "llamacpp-np16": {"cmd": [a.llama_bin, "-m", a.gguf, "-ngl", "99", "--port", "8200",
                                  "-np", "16", "-c", "32768"],
                          "url": "http://127.0.0.1:8200", "model": MODEL,
                          "note": "đã chỉnh: 16 slot song song, ctx 32768 (2048/slot)"},
        "ollama": {"cmd": ["ollama", "serve"], "env": {"OLLAMA_HOST": "127.0.0.1:11500"},
                   "url": "http://127.0.0.1:11500", "model": "mie-qwen05-f16",
                   "note": "mặc định của Ollama 0.40.16 (OLLAMA_NUM_PARALLEL mặc định)"},
        "ollama-np16": {"cmd": ["ollama", "serve"],
                        "env": {"OLLAMA_HOST": "127.0.0.1:11500", "OLLAMA_NUM_PARALLEL": "16"},
                        "url": "http://127.0.0.1:11500", "model": "mie-qwen05-f16",
                        "note": "đã chỉnh: OLLAMA_NUM_PARALLEL=16"},
        "vllm": {"cmd": [a.vllm, "serve", str(snap), "--served-model-name", MODEL,
                         "--dtype", "half", "--max-model-len", "2048",
                         "--gpu-memory-utilization", "0.85", "--port", "8100"],
                 "url": "http://127.0.0.1:8100", "model": MODEL,
                 "note": "vLLM 0.34.0, gần mặc định: dtype half (Turing không có bf16), "
                         "max-model-len 2048 và gpu-memory-utilization 0.85 để vừa 4 GB"},
    }


def wait_ready(url: str, model: str, proc: subprocess.Popen, timeout: float = 600) -> None:
    t0 = time.time()
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server thoát sớm (mã {proc.returncode})")
        try:
            r = httpx.post(url + "/v1/chat/completions", json=body, timeout=60)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise TimeoutError(url)


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="ours,llamacpp,llamacpp-np16,ollama,ollama-np16,vllm")
    ap.add_argument("--llama-bin", default=str(HOME / "scratch-q4/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=str(HOME / "scratch-q4/qwen2.5-0.5b-f16.gguf"))
    ap.add_argument("--vllm", default=str(HOME / "scratch-q4/vllm/.venv/bin/vllm"))
    a = ap.parse_args()
    table = {}
    out_path = Path("results/compare_engines.json")
    if out_path.exists():
        table = json.loads(out_path.read_text())
    E = engines(a)
    for name in a.engines.split(","):
        e = E[name]
        if gpu_used_mib() > 300:
            raise SystemExit(f"GPU đang bị chiếm ({gpu_used_mib()} MiB) — tắt tiến trình khác trước")
        log = open(f"results/raw/server-{name}.log", "w")  # noqa: SIM115 - đóng ở finally
        proc = subprocess.Popen(e["cmd"], stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **e.get("env", {})}, start_new_session=True)
        rows = []
        try:
            wait_ready(e["url"], e["model"], proc)
            vram = gpu_used_mib()
            for rate, n, seed in LOADS:
                tag = f"-cmp-{name}"
                subprocess.run(["uv", "run", "python", "-m", "bench.http_load", "--url", e["url"],
                                "--model", e["model"], "--rate", str(rate), "--n", str(n),
                                "--seed", str(seed), f"--tag={tag}"], check=True)
                res = json.loads(Path(f"results/http-r{rate:g}-n{n}-s{seed}{tag}.json").read_text())
                s = res["summary"]
                rows.append({"rate": rate, "n": n, "tok_s": s["throughput_tok_s"],
                             "ttft_p50": s["ttft"]["p50"], "ttft_p99": s["ttft"]["p99"],
                             "tpot_p50_ms": s["tpot"]["p50"] * 1e3,
                             "tpot_p99_ms": s["tpot"]["p99"] * 1e3,
                             "rejected_429": res["rejected_429"],
                             "tokens": [res["tokens_received"], res["tokens_requested_completed"]],
                             "temp_c": res["gpu_after"].get("temperature.gpu")
                             if isinstance(res.get("gpu_after"), dict) else None})
            table[name] = {"note": e["note"], "vram_mib_after_load": vram, "loads": rows}
        except Exception as ex:  # noqa: BLE001 - ghi lý do không chạy được, đó cũng là kết quả
            table[name] = {"note": e["note"], "error": repr(ex), "loads": rows}
            print(f"{name}: LỖI {ex!r}")
        finally:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            log.close()
            time.sleep(5)
        out_path.write_text(json.dumps(table, indent=1, ensure_ascii=False))
    for name, t in table.items():
        for r in t.get("loads", []):
            print(f"{name:14} r={r['rate']:<4} {r['tok_s']:7.1f} tok/s TTFT p50/p99 "
                  f"{r['ttft_p50']:.3f}/{r['ttft_p99']:.3f} s TPOT p50/p99 "
                  f"{r['tpot_p50_ms']:.1f}/{r['tpot_p99_ms']:.1f} ms 429 {r['rejected_429']} "
                  f"token {r['tokens'][0]}/{r['tokens'][1]}")


if __name__ == "__main__":
    main()
