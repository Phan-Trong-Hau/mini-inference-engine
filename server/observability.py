"""Metrics Prometheus và trace OpenTelemetry (khối 7, tuần 15).

Metrics: KHÔNG có label theo request id/prompt (bẫy weeks/Q2.md: mỗi giá trị label là một chuỗi
thời gian riêng → hàng triệu chuỗi, Prometheus hết RAM). Label chỉ có tập giá trị nhỏ cố định:
endpoint, mã HTTP, finish_reason.

Trace: mỗi request một span gốc `request` với ba span con `queue` → `prefill` → `decode`, dựng
SAU khi request xong từ các mốc thời gian engine đã ghi (perf_counter). Cách này không thêm việc
gì vào luồng engine (đường nóng) và vẫn cho Jaeger dòng thời gian đúng từng request.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

log = logging.getLogger("mie.obs")

# Thang histogram theo độ lớn thật đo ở Q1: TTFT 20 ms – vài chục giây; TPOT 5 – 300 ms.
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
TPOT_BUCKETS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1)
STEP_BUCKETS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        r = self.registry = registry or CollectorRegistry()
        self.requests = Counter("mie_requests_total", "Request HTTP theo endpoint và mã",
                                ["endpoint", "code"], registry=r)
        self.finished = Counter("mie_finished_total", "Request xong theo lý do",
                                ["reason"], registry=r)
        self.waiting = Gauge("mie_queue_waiting", "Chuỗi trong hàng đợi engine", registry=r)
        self.running = Gauge("mie_batch_running", "Chuỗi đang chạy (trong batch)", registry=r)
        self.batch = Histogram("mie_step_batch_size", "Số chuỗi mỗi bước",
                               buckets=(1, 2, 4, 8, 12, 16, 24, 32), registry=r)
        self.step = Histogram("mie_step_seconds", "Thời gian một bước engine",
                              buckets=STEP_BUCKETS, registry=r)
        self.kv_used = Gauge("mie_kv_blocks_used", "Block KV đang cấp", registry=r)
        self.kv_total = Gauge("mie_kv_blocks_total", "Tổng block KV", registry=r)
        self.preempt = Counter("mie_preemptions_total", "Số lần preempt", registry=r)
        self.ttft = Histogram("mie_ttft_seconds", "Time to first token", buckets=TTFT_BUCKETS,
                              registry=r)
        self.tpot = Histogram("mie_tpot_seconds", "Time per output token", buckets=TPOT_BUCKETS,
                              registry=r)
        self.queue_time = Histogram("mie_queue_seconds", "Thời gian chờ trước khi vào batch",
                                    buckets=TTFT_BUCKETS, registry=r)
        self.tokens = Counter("mie_output_tokens_total", "Token đầu ra", registry=r)
        self.prompt_tokens = Counter("mie_prompt_tokens_total", "Token prompt", registry=r)
        self.rejected = Counter("mie_rejected_total", "Request bị từ chối", ["reason"], registry=r)
        # GPU (đọc nvidia-smi trong luồng nền; không dùng event loop, không dùng luồng engine)
        self.gpu = {k: Gauge(f"mie_gpu_{k}", d, registry=r) for k, d in [
            ("temperature_celsius", "Nhiệt độ GPU"), ("sm_clock_mhz", "Xung SM"),
            ("mem_clock_mhz", "Xung bộ nhớ"), ("power_watts", "Công suất"),
            ("memory_used_mib", "VRAM đang dùng"), ("utilization_percent", "GPU bận %")]}
        self._prev_preempt = 0

    def on_step(self, worker, outs, dt) -> None:
        """Hook trong luồng engine (rẻ: vài phép cộng, không đồng bộ GPU)."""
        self.step.observe(dt)
        self.batch.observe(len(outs))
        self.tokens.inc(len(outs))
        p = worker.preemptions
        if p > self._prev_preempt:
            self.preempt.inc(p - self._prev_preempt)
            self._prev_preempt = p

    def refresh(self, worker) -> None:
        self.waiting.set(worker.num_waiting)
        self.running.set(worker.num_running)
        self.kv_used.set(worker.kv_used_blocks)

    def on_finish(self, timing: dict | None, reason: str) -> None:
        self.finished.labels(reason).inc()
        if not timing:
            return
        self.prompt_tokens.inc(timing["prompt_len"])
        if timing["first_scheduled"] is not None:
            self.queue_time.observe(timing["first_scheduled"] - timing["arrival"])
        if timing["first_token"] is not None:
            self.ttft.observe(timing["first_token"] - timing["arrival"])
            n = timing["output_len"]
            if n > 1 and timing["last_token"] is not None:
                self.tpot.observe((timing["last_token"] - timing["first_token"]) / (n - 1))


GPU_Q = "temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu"


def start_gpu_poller(m: Metrics, period: float = 2.0) -> threading.Event:
    stop = threading.Event()
    keys = ["temperature_celsius", "sm_clock_mhz", "mem_clock_mhz", "power_watts",
            "memory_used_mib", "utilization_percent"]

    def run():
        while not stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={GPU_Q}", "--format=csv,noheader,nounits"],
                    text=True, timeout=5).splitlines()[0]
                for k, v in zip(keys, out.split(",")):
                    try:
                        m.gpu[k].set(float(v))
                    except ValueError:
                        pass
            except Exception:  # noqa: BLE001 — không có GPU/nvidia-smi: bỏ qua
                return
            stop.wait(period)

    threading.Thread(target=run, name="gpu-poller", daemon=True).start()
    return stop


class Tracer:
    """Span OTLP/HTTP tới Jaeger nếu đặt OTEL_EXPORTER_OTLP_ENDPOINT; không đặt thì tắt."""

    def __init__(self, endpoint: str | None = None, service: str = "mini-inference-engine"):
        self.enabled = False
        endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        if not endpoint:
            return
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        self.provider = TracerProvider(resource=Resource.create({"service.name": service}))
        self.provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
        self.tracer = self.provider.get_tracer("mie")
        self._trace = trace
        # perf_counter (đơn điệu, mốc engine) → epoch ns (OTel cần)
        self._off = time.time_ns() - time.perf_counter_ns()
        self.enabled = True

    def _ns(self, pc: float) -> int:
        return int(pc * 1e9) + self._off

    def record(self, req_id: str, endpoint: str, timing: dict | None, reason: str,
               end: float) -> None:
        if not self.enabled or not timing:
            return
        t = self._trace
        a, s, f, last = (timing["arrival"], timing["first_scheduled"], timing["first_token"],
                         timing["last_token"])
        root = self.tracer.start_span("request", start_time=self._ns(a), attributes={
            "request.id": req_id, "http.route": endpoint, "finish_reason": reason,
            "prompt_tokens": timing["prompt_len"], "output_tokens": timing["output_len"],
            "preemptions": timing["preemptions"]})
        ctx = t.set_span_in_context(root)
        if s is not None:
            self.tracer.start_span("queue", context=ctx, start_time=self._ns(a)).end(self._ns(s))
            if f is not None:
                self.tracer.start_span("prefill", context=ctx, start_time=self._ns(s),
                                       attributes={"tokens": timing["prompt_len"]}
                                       ).end(self._ns(f))
                if last is not None and last > f:
                    self.tracer.start_span("decode", context=ctx, start_time=self._ns(f),
                                           attributes={"tokens": timing["output_len"] - 1}
                                           ).end(self._ns(last))
        root.end(self._ns(end))

    def shutdown(self) -> None:
        if self.enabled:
            self.provider.shutdown()
