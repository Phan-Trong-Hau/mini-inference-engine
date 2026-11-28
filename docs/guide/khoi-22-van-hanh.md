# Khối 22 (tuần 46–47): Vận hành thật — cắm vào AIP-01, soak, nhiệt, tiêm lỗi

> Mục tiêu khối: adapter trong llm-gateway, gateway fallback khi engine 429; game day (tắt engine giữa stream, quá tải); soak 8 giờ với VRAM/RAM theo thời gian; throttle nhiệt; tiêm lỗi (OOM, request rất dài, client chậm); RUNBOOK. Nghiệm thu: **bộ nhớ phẳng; không sập**. Kết quả: adapter + fallback chạy với engine thật (quá tải → 37/40 fallback, 40/40 ok; SIGKILL giữa stream → `stream_interrupted`); **soak 7,97 giờ liên tục, 26 086 request ok, 0 lỗi, 0 lần sập, 0 khoảng trống (máy không ngủ)**; VRAM tăng 3 460 → 3 552 MiB trong 3,9 giờ đầu rồi **phẳng tuyệt đối 4 giờ cuối**; RSS + swap của server 748 → 751 MiB trong 4 giờ (phẳng); KV về 0 khi rảnh; TTFT p99 mỗi phút 0,27 s và TPOT p50 6,6–6,9 ms suốt 8 giờ. Nhiệt: −0,8% thông lượng từ 60 → 74 °C. Tiêm lỗi: 4/4 tình huống đúng hành vi mong đợi.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| llm-gateway `gateway/providers/mini_engine.py` | adapter: dùng lại wire OpenAI-compatible, **từ chối trước** tham số engine không hỗ trợ (`unsupported`), caps = temperature/top_p/seed/stop |
| llm-gateway `tests/test_mini_engine.py` | 13 test hợp đồng (fixture chép từ SSE thật của engine) + 1 test sống (`MINI_ENGINE_URL`) |
| llm-gateway `bench/gameday_mini_engine.py` | engine thật (GPU) + fakeprovider qua socket; quá tải, SIGKILL giữa stream |
| `tools/fault_inject.py` | prompt quá dài, gần-OOM KV, client chậm, SIGKILL |
| `tools/thermal.py` | tok/s theo nhiệt độ / xung / lý do throttle |
| `tools/soak.py` | soak open-loop, mẫu mỗi phút, `--summarize` (khoảng trống > 120 s = máy ngủ) |
| `docs/RUNBOOK.md` | triệu chứng → metric → xử lý, cho từng sự cố đã kích hoạt thật |

## 1. Adapter và luật fallback

### Hình dung
Người điều phối (gateway) chỉ được đổi đầu bếp **trước khi món đầu tiên ra bàn**. Bếp báo "đầy" (429) → đổi bếp ngay; bếp cháy giữa bữa → báo khách "bữa bị gián đoạn", không lén mang món bếp khác ra ghép.

### Cơ chế
Engine trả 400 cho **mọi** trường lạ (pydantic `extra="forbid"`). Gateway coi 400 = `rejected`, không retry, không fallback → nếu adapter gửi `tools` tới engine, request chết thay vì được chuyển sang model có tools. Nên adapter từ chối **trước khi gửi** với `unsupported`, và `caps` giúp router lọc engine từ đầu.

### Kiểm chứng (game day, engine thật trên GTX 1650)
`cd ../llm-gateway && uv run python -m bench.gameday_mini_engine` → bench/results/gameday_mini_engine.json:
| Pha | Kết quả |
|---|---|
| A. 10 request tuần tự | 10/10 từ engine |
| B. 40 request cùng lúc, engine `--max-queue 2` | 3 engine + **37 fallback** (`rate_limited`), **40/40 ok** |
| C. SIGKILL khi 2 stream đã có nội dung | 2/2 → `stream_interrupted` (không đổi model giữa câu) |
| C'. 15 request sau đó | 15/15 fallback (`transport`); breaker **vẫn đóng** vì cần ≥ 20 sự kiện trong 30 s (`min_calls`) — đúng thiết kế, đã ghi trong STATUS của gateway |

## 2. Tiêm lỗi (`uv run python -m tools.fault_inject` → results/fault_inject.json)
| Tình huống | Kết quả |
|---|---|
| Prompt ~9 000 token > max_model_len 4 096 | **400 ngay**: `prompt 9030 token ≥ max_model_len 4096` |
| 64 prompt ~3 700 token đồng thời, 200 token ra | **64/64 xong** trong 121 s, 0 lỗi, 0 preempt, KV về 0 (xem bẫy 2: pool > max_batch × max_model_len) |
| 4 client đọc 2 dòng/s + 8 client thường | TPOT client thường **16,7 ms** (đối chứng 12 client thường: 24,0 ms) — không bị kéo theo; 4/4 client chậm vẫn xong; KV về 0 |
| SIGKILL server giữa stream 2 000 token | client nhận 451 token rồi `RemoteProtocolError`, **không có `[DONE]`** (phân biệt được với kết thúc bình thường); khởi động lại 2,6 s, request kế tiếp ok |

## 3. Nhiệt (`uv run python -m tools.thermal --minutes 12 --batch 16` → results/thermal.json)
| Nhiệt độ | n đợt | tok/s (trung vị) | xung SM |
|---|---|---|---|
| 60–64 °C | 4 | 706,0 | 1 650 MHz |
| 65–69 °C | 74 | 701,7 | 1 522 |
| 70–74 °C | 164 | 698,3 | 1 522 |
Lý do throttle duy nhất: **0x4 (giới hạn công suất phần mềm)**, chưa lần nào nhiệt. Tương quan tok/s–xung SM **−0,06**: decode memory-bound nên xung SM giảm 8% gần như không đổi thông lượng (−0,8%); xung bộ nhớ không đổi. Hệ quả cho đo đạc: so số đo khác ngày vẫn phải ghi nhiệt độ, nhưng trên máy này sai lệch do nhiệt ≤ 1%.

## 4. Soak 8 giờ
`systemd-inhibit --what=sleep:idle:handle-lid-switch uv run python -m tools.soak --hours 8 --rate 1.0 --out results/soak/soak-8h.jsonl` (2026-11-27 23:12 → 2026-11-28 07:10, cắm sạc). Tải: 1 req/s Poisson — 80% chat 32–128 token, 10% prompt ~1 500 token, 10% client bỏ đi sau 5 token. Mẫu mỗi phút (479 mẫu); tóm tắt `results/soak/soak-8h.summary.json`; RSS + swap đo song song `results/soak/soak-8h.rss_swap.txt`.

| Giờ | VRAM min–max (MiB) | TTFT p99 (trung vị theo phút) | TPOT p50 | request ok |
|---|---|---|---|---|
| 0 | 3 460–3 631 | 0,271 s | 6,83 ms | 3 144 |
| 1 | 3 480–3 514 | 0,275 | 6,90 | 3 237 |
| 2 | 3 498–3 520 | 0,270 | 6,94 | 3 246 |
| 3 | 3 520–3 552 | 0,272 | 6,73 | 3 191 |
| 4 | 3 552–3 552 | 0,270 | 6,60 | 3 240 |
| 5 | 3 552–3 552 | 0,270 | 6,57 | 3 328 |
| 6 | 3 552–3 552 | 0,273 | 6,59 | 3 402 |
| 7 | 3 552–3 552 | 0,275 | 6,57 | 3 298 |

- **Không sập**: 0 lỗi HTTP, 0 sự kiện server thoát, 26 086 ok + 2 849 client bỏ đi (có chủ đích), 0 lần 429.
- **VRAM**: +92 MiB trong 3,9 giờ đầu (caching allocator của PyTorch giữ thêm khối cho các shape prefill mới gặp), sau đó **không đổi một MiB nào trong 4 giờ**. Đây là "phẳng sau ấm máy", không phải rò.
- **RAM**: RSS giảm 1 008 → 322 MiB — **do bị swap ra** (máy dùng 6 GB swap vì trình duyệt), không phải giải phóng; RSS + VmSwap đo song song: **748,4 → 750,8 MiB trong 4 giờ cuối** (+0,3%) — phẳng.
- **KV**: tối đa 143 block, về 0 khi rảnh ở cuối.
- **Độ trễ không trôi**: TTFT p99 0,27 s (do prompt ~1 500 token chen vào), TPOT 6,6–6,9 ms suốt 8 giờ.
- Giới hạn trung thực: tải 1 req/s là tải nhẹ (GPU nhiều lúc rảnh, 50–71 °C); soak ở tải gần bão hoà chưa làm.

## 5. Bẫy đã gặp thật
1. **Đếm chunk role làm token**: chunk đầu của SSE có `"content": ""` → khớp chuỗi `'"content"'` → TTFT đo được 3 ms (vô lý). Sửa: parse JSON, chỉ đếm content khác rỗng (`has_content`). Bài học: TTFT nhỏ hơn thời gian một bước forward là dấu hiệu đo sai.
2. **"Gần OOM" không gây OOM**: 48 rồi 64 prompt dài vẫn 0 preempt — vì pool 11 028 block × 16 = 176k token > `max_batch` 32 × `max_model_len` 4 096. Admission control làm OOM KV không xảy ra với cấu hình mặc định; ghi lại thay vì "cố" tạo OOM.
3. **RSS giảm giữa soak** (1 008 → 322 MiB): không phải giải phóng bộ nhớ mà **bị swap ra** (máy dùng 6 GB swap vì trình duyệt). Phải theo dõi RSS + VmSwap (`results/soak/soak-8h.rss_swap.txt`).
4. Ledger SQLite của game day giữ lại giữa các lần chạy → `UNIQUE constraint failed`; xoá ở đầu script.
5. Đổi pha C game day: bản đầu đếm "đã có nội dung" từ cả câu trả lời của model dự phòng → giết engine trước khi stream của engine có byte nào. Chỉ đếm khi `call.model == "mie"`.

## 6. Bài tập cho bạn
1. Chạy game day: `cd ../llm-gateway && uv run python -m bench.gameday_mini_engine`; đổi `--max-queue 2` thành 8 và giải thích số fallback mới.
2. Thêm vào `tools/soak.py` cột VmSwap và tổng RSS + swap; chạy 30 phút (`--hours 0.5`).
3. Tạo preempt thật: `uv run python -m server --max-batch 64` rồi chạy lại `tools.fault_inject` — kỳ vọng `preemptions > 0`, mọi request vẫn xong, KV về 0.
4. Viết mục RUNBOOK cho "lỗi CUDA (Xid)" — tra `dmesg`, mã Xid 13/31/43/79.

## 7. Câu hỏi phỏng vấn
1. Vì sao gateway chỉ fallback trước byte đầu? *Gợi ý: không ghép câu hai model; client đã nhận một phần.*
2. Engine trả 400 cho trường lạ — gateway xử lý thế nào để vẫn phục vụ được? *Gợi ý: từ chối trước bằng `unsupported` + caps.*
3. Soak đo gì, và "bộ nhớ phẳng" nghĩa là gì cụ thể? *Gợi ý: VRAM, RSS + swap, block KV khi rảnh; độ dốc nửa sau vs nửa đầu.*
4. Vì sao throttle nhiệt gần như không ảnh hưởng decode trên máy này? *Gợi ý: memory-bound, xung bộ nhớ không đổi, giới hạn công suất 0x4.*
5. Làm sao biết laptop đã ngủ giữa soak? *Gợi ý: khoảng trống thời gian giữa hai mẫu; systemd-inhibit.*
6. Client đọc chậm có làm engine chậm không? *Gợi ý: không — token xếp hàng phía server; rủi ro là RAM với max_tokens lớn.*
7. Admission control ngăn OOM KV thế nào? *Gợi ý: pool ≥ max_batch × max_model_len, hàng đợi có trần → 429.*
