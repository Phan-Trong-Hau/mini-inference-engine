# Ghi chú: Kiến trúc Qwen2.5-0.5B-Instruct

Nộp của khối 1, tuần 1. Mọi con số ở đây tái tạo được bằng `uv run python -m tools.count_params`.

## 1. Cấu hình (từ `config.json`)

| Trường | Giá trị | Ý nghĩa |
|---|---|---|
| hidden_size | 896 | chiều vector của mỗi token khi đi qua model |
| num_hidden_layers | 24 | số decoder block |
| num_attention_heads | 14 | số head Q |
| num_key_value_heads | 2 | số head K/V (GQA: 7 head Q dùng chung 1 head KV) |
| head_dim | 896 / 14 = 64 | |
| intermediate_size | 4864 | chiều ẩn của MLP |
| vocab_size | 151 936 | |
| rope_theta | 1 000 000 | cơ số tần số RoPE |
| rms_norm_eps | 1e-6 | |
| tie_word_embeddings | true | lm_head dùng chung ma trận với embed_tokens |
| torch_dtype (file) | bfloat16 | ta nạp và ép sang fp16 (GPU) hoặc fp32 (CPU) |

`generation_config.json` có `repetition_penalty: 1.1, top_k: 20, top_p: 0.8, temperature: 0.7`. HF `generate()` tự áp các giá trị này nếu không ghi đè.

## 2. Danh sách tensor (290 tensor)

Một layer (`model.layers.{i}.`, i = 0..23), 12 tensor:

| Tensor | Shape | Ghi chú |
|---|---|---|
| input_layernorm.weight | [896] | RMSNorm trước attention |
| self_attn.q_proj.weight / bias | [896, 896] / [896] | 14 head × 64 |
| self_attn.k_proj.weight / bias | [128, 896] / [128] | **2 head KV × 64 = 128 hàng** |
| self_attn.v_proj.weight / bias | [128, 896] / [128] | như k |
| self_attn.o_proj.weight | [896, 896] | không bias |
| post_attention_layernorm.weight | [896] | RMSNorm trước MLP |
| mlp.gate_proj.weight | [4864, 896] | |
| mlp.up_proj.weight | [4864, 896] | |
| mlp.down_proj.weight | [896, 4864] | |

Ngoài layer: `model.embed_tokens.weight [151936, 896]`, `model.norm.weight [896]`. **Không có `lm_head.weight`** trong file: vì `tie_word_embeddings=true`, logits = `h · Eᵀ` với E là chính ma trận embedding. Bẫy: tưởng file thiếu lm_head. Code: `engine/model.py` trong `Qwen2.load` gán `w["lm_head.weight"] = w["embed_tokens.weight"]` (cùng bộ nhớ, test `test_param_count_matches_file` kiểm `data_ptr` bằng nhau).

Quy ước PyTorch: `F.linear(x, W)` tính `x · Wᵀ`, nên W có shape `[out, in]`. Vì vậy k_proj là `[128, 896]`: 128 đầu ra (2 head × 64), 896 đầu vào.

## 3. Đếm tham số bằng tay

- Embedding: 151 936 × 896 = **136 134 656**
- Attention mỗi layer: q 896·896 + 896 = 803 712; k 128·896 + 128 = 114 816; v 114 816; o 896·896 = 802 816 → **1 836 160**
- MLP mỗi layer: 3 × 4864 × 896 = **13 074 432**
- 2 norm: 1 792
- Mỗi layer: 14 912 384; × 24 = 357 897 216
- Final norm: 896
- **Tổng: 494 032 768**. File: 494 032 768. Sai lệch **0,000%** (nghiệm thu ±0,1%).

MLP chiếm 88% tham số mỗi layer; embedding chiếm 28% toàn model (vocab lớn, hidden nhỏ).

## 4. FLOP và byte mỗi token

Một phép nhân ma trận–vector với ma trận `[out, in]` tốn `2·out·in` FLOP (mỗi phần tử: 1 nhân + 1 cộng).

- Tham số tham gia nhân ma trận mỗi token: 24 × (q 802 816 + k,v 229 376 + o 802 816 + MLP 13 074 432) + lm_head 136 134 656 = **493 961 216**
- FLOP matmul/token ≈ 2 × 493,96 M = **0,988 GFLOP**
- Attention (QKᵀ và PV) ở ngữ cảnh n: 24 × 2 × 2 × 14 × 64 × n = 86 016·n FLOP; n = 512 → 0,044 GFLOP (≈4,5% matmul).
- **Byte phải đọc mỗi bước decode (batch 1, fp16):** toàn bộ trọng số matmul một lần = 493,96 M × 2 B ≈ **988 MB**, cộng KV cache: 12 288 B/token × n (n = 512 → 6,3 MB).
- Cường độ số học decode batch 1 ≈ 0,988 GFLOP / 0,988 GB ≈ **1 FLOP/byte**. GPU nào cũng có “điểm gãy” roofline cỡ hàng chục FLOP/byte, nên decode batch 1 bị chặn hoàn toàn bởi băng thông bộ nhớ (đo cụ thể ở khối 2).

## 5. Bốn thành phần đặc trưng

**RMSNorm.** `y = x / sqrt(mean(x²) + ε) · w`. Không trừ trung bình, không bias (khác LayerNorm). Tính bằng fp32 rồi ép về dtype gốc trước khi nhân `w` (giống HF). Code: `engine/model.py` hàm `rms_norm`.

**RoPE.** Với cặp chiều (i, i+32) của mỗi head, xoay vector một góc `θ_i · p` với `θ_i = theta^(−2i/64)`, p là vị trí. Kiểu `rotate_half` của HF: `x·cos + rotate_half(x)·sin`, `rotate_half([a, b]) = [−b, a]` (a là 32 chiều đầu, b là 32 chiều sau). Chỉ áp cho Q và K, không cho V. Tích vô hướng q_m·k_n sau khi xoay chỉ phụ thuộc m − n → mã hoá vị trí tương đối. Code: `rope`, `Qwen2._cos_sin`.

**GQA.** 14 head Q nhưng chỉ 2 head KV; head Q thứ h dùng head KV thứ h // 7. KV cache nhỏ đi 7 lần: 2 (K,V) × 24 layer × 2 head × 64 × 2 byte = 12 KiB/token thay vì 84 KiB. Code: `F.scaled_dot_product_attention(..., enable_gqa=True)`.

**SwiGLU.** `MLP(x) = down( silu(gate(x)) ⊙ up(x) )`, `silu(z) = z·σ(z)`. Ba ma trận thay vì hai; cổng `gate` quyết định chiều nào được đi qua.

## 6. Một decoder block

```
x ─┬─ RMSNorm ─ q,k,v (có bias) ─ RoPE(q,k) ─ ghi k,v vào cache ─ attention (causal, GQA) ─ o_proj ─┐
   └───────────────────────────────────────────────────────────────────────────────────── + ◄───┘
x ─┬─ RMSNorm ─ gate ─ silu ─┐
   │          └─ up ─────── ⊙ ─ down ─┐
   └──────────────────────────────── + ◄┘
```

Sau 24 block: RMSNorm cuối → lm_head (= Eᵀ) → logits 151 936 chiều.
