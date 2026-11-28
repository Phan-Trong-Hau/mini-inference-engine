# Hướng dẫn đọc tài liệu

## Bước 1: Hiểu dự án là gì (khoảng 1 giờ)

1. [README của project](../README.md): giới thiệu ngắn.
2. [Bản thiết kế](superpowers/specs/2026-11-26-mini-inference-engine-design.md): vì sao làm, mục tiêu, những gì cấm làm, vì sao chọn cách học xen kẽ CUDA và engine.
3. [PLAN.md](PLAN.md): lộ trình 52 tuần chia thành 24 khối, kèm các mục tiêu đo được.

## Bước 2: Hiểu hệ thống trông thế nào (khoảng 1 giờ)

4. [SPEC.md](SPEC.md): yêu cầu, API, **định nghĩa các số đo** (TTFT, TPOT, MBU…). Phải đọc trước khi xem số liệu.
5. [ARCHITECTURE.md](ARCHITECTURE.md): các khối ghép với nhau ra sao, vòng đời một request, bố trí bộ nhớ KV.
6. [BENCHMARK.md](BENCHMARK.md): đo thế nào để con số đáng tin.

## Bước 3: Học từng khối theo đúng thứ tự (phần chính)

Mở [docs/guide/README.md](guide/README.md) rồi đọc **lần lượt từ khối 1**, vì khối sau dùng kiến thức của khối trước. Với mỗi khối:

1. **Đọc bài hướng dẫn** trong `docs/guide/`.
2. Xem **việc từng buổi** của tuần đó trong `docs/weeks/Q1.md` … `Q4.md`.
3. Đọc **ghi chú sâu** và **ADR** đi kèm (bảng dưới).
4. Đọc **paper** của khối trong [READING.md](READING.md).
5. **Làm bài tập tự viết lại** ở cuối hướng dẫn, chạy lệnh test để tự kiểm.
6. Trả lời **câu hỏi phỏng vấn** ở cuối hướng dẫn mà không nhìn gợi ý.

| Thứ tự | Hướng dẫn | Đọc kèm |
|---|---|---|
| 1 | [Khối 1: Qwen2 và forward pass](guide/khoi-01-qwen2-forward.md) | [notes/qwen2](notes/qwen2.md) |
| 2 | [Khối 2: GPU từ bên trong](guide/khoi-02-gpu-tu-ben-trong.md) | [notes/gpu-basics](notes/gpu-basics.md), [notes/roofline](notes/roofline.md), [ADR-0001](adr/0001-cuda-toolkit-13-2.md) |
| 3 | [Khối 3: KV cache, sampling, đo đạc](guide/khoi-03-kv-cache-sampling-do-dac.md) | [BASELINE](BASELINE.md) |
| 4 | [Khối 4: Reduction, softmax, RMSNorm](guide/khoi-04-reduction-softmax-rmsnorm.md) | [notes/reduction](notes/reduction.md) |
| 5 | [Khối 5: Paged KV, continuous batching](guide/khoi-05-paged-kv-continuous-batching.md) | [ADR-0003](adr/0003-preemption-recompute.md) |
| 6 | [Khối 6: GEMV](guide/khoi-06-gemv.md) | [notes/gemv](notes/gemv.md), [ADR-0002](adr/0002-gemv-tu-viet-cho-linear-batch-nho.md) |
| 7 | [Tuần 13: Cổng quý 1](guide/tuan-13-cong-q1.md) | [notes/giai-thich-tung-ms](notes/giai-thich-tung-ms.md) (tự phỏng vấn) |
| 8 | [Khối 7: Server và quan sát](guide/khoi-07-server-quan-sat.md) | |
| 9 | [Khối 8: GEMM](guide/khoi-08-gemm.md) | [notes/gemm](notes/gemm.md), [ADR-0004](adr/0004-hieu-chinh-muc-tieu-gemm.md) |
| 10 | [Khối 9: GEMM vào prefill, CUDA Graphs](guide/khoi-09-gemm-prefill-cuda-graphs.md) | [ADR-0005](adr/0005-gemm-v5-va-cuda-graphs-trong-engine.md) |
| 11 | [Khối 10: Attention](guide/khoi-10-attention.md) | [notes/attention](notes/attention.md) |
| 12 | [Khối 11: Attention vào engine, fusion](guide/khoi-11-attention-vao-engine-fusion.md) | |
| 13 | [Khối 12: Triton](guide/khoi-12-triton.md) | [notes/triton](notes/triton.md), [ADR-0006](adr/0006-triton-hay-cuda.md) |
| 14 | [Tuần 26: Cổng quý 2](guide/tuan-26-cong-q2.md) | [notes/cong-q2](notes/cong-q2.md) (tự phỏng vấn) |
| 15 | [Khối 13: Kernel lượng tử hoá](guide/khoi-13-kernel-luong-tu.md) | [ADR-0007](adr/0007-luong-tu-hoa.md) |
| 16 | [Khối 14: Model lượng tử hoá](guide/khoi-14-model-luong-tu.md) | [notes/vram-budget](notes/vram-budget.md) |
| 17 | [Khối 15: Sampling trên GPU, điểm đồng bộ](guide/khoi-15-sampling-gpu.md) | |
| 18 | [Khối 16: Prefix cache, chunked prefill, chính sách](guide/khoi-16-prefix-cache-chunked-scheduler.md) | |
| 19 | [Khối 17: Allocator và chi phí host](guide/khoi-17-allocator-host-overhead.md) | |
| 20 | [Khối 18: Speculative decoding, structured output](guide/khoi-18-speculative-structured.md) | [notes/vram-budget](notes/vram-budget.md) |
| 21 | [Tuần 39: Cổng quý 3](guide/tuan-39-cong-q3.md) | [notes/cong-q3](notes/cong-q3.md) (tự phỏng vấn), [ADR-0008](adr/0008-thuat-toan-phuc-vu-q3.md) |
| 22 | [Khối 19: Tensor Core](guide/khoi-19-tensor-core.md) | [notes/tensor-core](notes/tensor-core.md) |
| 23 | [Khối 20: So sánh công bằng](guide/khoi-20-so-sanh-cong-bang.md) | [notes/so-sanh-engine](notes/so-sanh-engine.md), [ADR-0009](adr/0009-doc-ma-vllm-sglang-llamacpp.md) |
| 24 | [Khối 21: Nhiều GPU (mô phỏng)](guide/khoi-21-nhieu-gpu.md) | [notes/multi-gpu](notes/multi-gpu.md) |
| 25 | [Khối 22: Vận hành thật](guide/khoi-22-van-hanh.md) | [RUNBOOK](RUNBOOK.md) |
| 26 | [Khối 23: Viết](guide/khoi-23-viet.md) | [GIAI-THICH](GIAI-THICH.md), [case-study](case-study.md), [articles/](articles/) |
| 27 | [Khối 24: Luyện phỏng vấn](guide/khoi-24-luyen-phong-van.md) | [drills/](../drills/README.md) |
| 28 | [Tuần 52: Cổng cuối v1.0](guide/tuan-52-cong-cuoi.md) | [notes/cong-q4](notes/cong-q4.md) |
| … | Các khối tiếp theo được thêm vào [docs/guide/README.md](guide/README.md) khi làm xong | |

**Mẹo:** khối 2 (roofline) là chìa khoá cho mọi khối sau. Hầu hết câu “vì sao nhanh, vì sao chậm” đều được trả lời bằng cách đặt con số lên roofline. Đọc khối 2 thật kỹ.

## Bước 4: Xem kết quả và việc còn dở

- [PERF.md](PERF.md): mọi tối ưu, mỗi dòng gồm trước, sau, vì sao và lệnh tái tạo, kể cả kết quả âm.
- [STATUS.md](STATUS.md): từng tuần xong, một phần hay NOT DONE, và phần dành cho người học.
- [docs/adr/](adr/): các quyết định kỹ thuật lớn và lý do.
- [DEMO.md](DEMO.md): chạy giao diện demo, kịch bản trailer 60 giây và bản trình bày 15 phút.
