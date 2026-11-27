# Danh sách điểm yếu (khối 24, tuần 50 buổi 4 — người làm tự đánh dấu)

Mỗi dòng là một chỗ mà dự án này (hoặc người phỏng vấn) dễ bắt được. Đánh dấu ✔ khi bạn giải thích được **không nhìn tài liệu**, trong ≤ 2 phút, kèm một con số đo của dự án.

## Kernel / GPU
- [ ] Vì sao reduction cần grid-stride + một atomic mỗi block, và v4 đạt 99,7% trần (khối 4)
- [ ] Softmax online vs 3 lượt: vì sao bản online **chậm hơn** trên máy này (khối 4, kết quả âm)
- [ ] GEMV: vì sao k/v 128 × 896 chỉ đạt 28% (độ trễ, không đủ byte để che) (khối 6)
- [ ] GEMM: register tiling, xung đột bank, vì sao double buffering âm (khối 8)
- [ ] Decode attention split-K: chọn số đoạn thế nào; vì sao dừng ở 56% (khối 10)
- [ ] INT4: lop3, giải nén tốn hơn byte tiết kiệm ở bản đầu (43% → 90%) (khối 13)
- [ ] Tensor Core: fragment m16n8k8, ldmatrix, vì sao GTX 1650 chậm ~10× (khối 19)
- [ ] Đọc SASS: nhận ra spill, LDG.128, HFMA2, HMMA

## Engine
- [ ] Paged KV: công thức slot, lãng phí ≤ 1 block/chuỗi
- [ ] Continuous batching: vì sao bão hoà ở ~4,5× trên laptop (điểm gãy roofline 34 FLOP/byte)
- [ ] Preempt recompute vs swap (ADR-0003)
- [ ] Prefix cache: refcount, eviction lá, không COW (khối 16)
- [ ] Chunked prefill: đánh đổi TTFT prompt dài lấy ITL (0,9 → 2,8 s)
- [ ] Speculative: công thức lấy mẫu từ chối; vì sao chỉ 1,21× (c = 0,27)
- [ ] CUDA Graph: điều kiện (shape cố định, không H2D trong lúc ghi), lợi ích chỉ −4% sau fusion

## Hệ thống
- [ ] Đo đúng: open-loop, coordinated omission, p99 cần bao nhiêu mẫu
- [ ] 429 + Retry-After và luật fallback trước byte đầu (AIP-01)
- [ ] Ring vs tree all-reduce, α–β; khi nào TP đáng (khối 21)
- [ ] So sánh công bằng với llama.cpp / Ollama / vLLM: mình thua ở đâu, vì sao (khối 20)
- [ ] System design 70B / 1 000 người: KV > trọng số

## Điểm yếu thật của dự án (phải tự nói ra trước khi bị hỏi)
- [ ] Chỉ một GPU, không Tensor Core: multi-GPU chỉ mô phỏng, Tensor Core chưa chạy trên phần cứng thật
- [ ] Python điều khiển bước: chi phí host ~2% ở B=1 nhưng sẽ lớn trên GPU nhanh hơn
- [ ] Không chồng bước kế (async scheduling) — NOT DONE khối 15
- [ ] Decode attention 56% < 60%; speculative < 1,3×
- [ ] Model nhỏ (0.5B–3B); không có tool calling, `response_format` qua HTTP
