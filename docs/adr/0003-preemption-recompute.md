# ADR-0003: Preemption bằng recompute, nạn nhân LIFO, không nhận mới trong bước có preempt

Ngày: 2026-11-27 (khối 5). Trạng thái: đã áp dụng. (ARCHITECTURE.md và SPEC.md gọi là “ADR-004” trong bản nháp kế hoạch; số thật là 0003.)

## Quyết định
- Hết block cho decode → preempt chuỗi **đến sau cùng** (LIFO), trả toàn bộ block, đưa về đầu hàng đợi; lần sau prefill lại prompt + output đã sinh.
- Bước nào đã preempt thì không nhận chuỗi mới (chống thrashing).
- Bất biến chống livelock (lỗi #3): `max_model_len ≤ num_blocks × block_size`; lưới an toàn: chuỗi một mình không grow được → `length`.

## Lý do
Model 0.5B: prefill lại ~200 token ~20 ms; swap 2,4 MB KV qua PCIe hai chiều cùng cỡ nhưng cần pinned buffer, stream riêng, quản lý bộ nhớ host. Recompute đơn giản và đúng (test `test_preemption_keeps_output`). Xem lại khi có prefix cache (Q3).
