"""Chạy server: uv run python -m server [--port 8000] [--demo] [--model ...] [--max-queue 256]

Quan sát (tuần 15): đặt OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 để gửi trace tới
Jaeger (deploy/docker-compose.yml); Prometheus đọc /metrics.
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from engine.engine import EngineConfig, LLMEngine
from server.app import create_app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")  # mặc định không mở ra mạng
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-queue", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-body-bytes", type=int, default=1 << 20)
    ap.add_argument("--demo", action="store_true",
                    help="bật UI demo /demo và /v1/demo/* (chỉ khi --host là loopback)")
    ap.add_argument("--otlp", default=None, help="endpoint OTLP/HTTP, vd http://localhost:4318")
    a = ap.parse_args()
    if a.demo and a.host not in ("127.0.0.1", "localhost", "::1"):
        ap.error("--demo chỉ dùng với --host loopback: /v1/demo/* cho phép bơm tải và xem trạng thái")
    logging.basicConfig(level=logging.INFO)
    eng = LLMEngine(EngineConfig(model=a.model, max_batch=a.max_batch,
                                 max_model_len=a.max_model_len))
    app = create_app(eng, model_name=a.model, max_queue=a.max_queue,
                     max_body_bytes=a.max_body_bytes, otlp_endpoint=a.otlp, demo=a.demo)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
