"""Ý tưởng AWQ (activation-aware weight quantization), tự viết bản tối giản (khối 14, tuần 29).

uv run python -m quant.awq --model Qwen/Qwen2.5-0.5B-Instruct  → results/raw/awq-<model>.pt

Quan sát: vài KÊNH ĐẦU VÀO có activation lớn hơn hẳn phần còn lại; sai số lượng tử ở cột trọng
số tương ứng bị khuếch đại bởi chính activation đó. Phép biến đổi tương đương
    y = x · Wᵀ = (x / s) · (W · diag(s))ᵀ
không đổi kết quả fp16, nhưng làm cột quan trọng (s > 1) có bước lượng tử TƯƠNG ĐỐI nhỏ hơn.
s = mean|x|^α (chuẩn hoá về trung bình nhân 1), α tìm lưới 0..1 để
    ‖X·Wᵀ − (X/s)·Q(W·diag(s))ᵀ‖²
nhỏ nhất trên tập calibration (wikitext-2 split TRAIN, khác split test dùng đo perplexity).
α = 0 ⇒ s = 1 ⇒ đúng là RTN.
1/s phải gộp được vào phép tính phía trước để không tốn gì lúc chạy:
  qkv, gate_up ← trọng số RMSNorm phía trước;  down ← hàng của up_proj (silu(g)·u tuyến tính theo u).
o_proj bỏ qua: đầu vào của nó là softmax·V, gộp được vào hàng của v_proj nhưng phải chung s cho
mọi head query dùng chung một head KV (GQA) — để dành.
Khác AWQ gốc: không clip trọng số, chỉ một lưới α theo từng ma trận.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from engine.config import model_dir
from engine.kv_cache import KVCache
from engine.model import AttnMeta, Qwen2
from quant.pack import QWeight

ALPHAS = [i / 10 for i in range(11)]


@torch.inference_mode()
def capture(model: Qwen2, samples: list[torch.Tensor], rows: int = 4096) -> dict[str, torch.Tensor]:
    """Đầu vào của qkv / gate_up / down mỗi layer (đường fused, fp16), lấy mẫu `rows` hàng."""
    names = {}
    for i in range(model.cfg.num_layers):
        p = f"layers.{i}."
        names[id(model.w[p + "qkv.weight"])] = p + "qkv"
        names[id(model.w[p + "gate_up.weight"])] = p + "gate_up"
        names[id(model.w[p + "mlp.down_proj.weight"])] = p + "down"
    got: dict[str, list[torch.Tensor]] = {}
    orig = model._linear
    per_call = rows // len(samples) + 1
    g = torch.Generator(device="cpu").manual_seed(0)

    def rec(x, w, b=None):
        n = names.get(id(w))
        if n is not None:  # lấy mẫu ngay và chuyển về CPU: giữ hết = 2,6 GB với 0.5B (OOM thật)
            idx = torch.randperm(x.shape[0], generator=g)[:per_call].to(x.device)
            got.setdefault(n, []).append(x[idx].cpu())
        return orig(x, w, b)

    model._linear = rec
    try:
        n = samples[0].numel()
        kv = KVCache(model.cfg, n // 16 + 1, 16, model.device, torch.float16)
        for s in samples:
            meta = AttnMeta.build_paged([(n, n, list(range(n // 16)))], 16, s.device)
            model.forward(s, torch.arange(n, device=s.device), meta, kv.k, kv.v)
    finally:
        model._linear = orig
    return {k: torch.cat(xs) for k, xs in got.items()}


@torch.inference_mode()
def search(x: torch.Tensor, w: torch.Tensor, bits: int) -> tuple[float, torch.Tensor, list]:
    xf, wf = x.float(), w.float()
    ref = xf @ wf.T
    mean = x.abs().float().mean(0).clamp_min(1e-4)
    best = (None, None, float("inf"))
    errs = []
    for a in ALPHAS:
        s = mean ** a
        s = s / (s.max() * s.min()).sqrt()
        qw = QWeight.from_float((wf * s).half(), bits).dequant_ref().float()
        e = ((xf / s) @ qw.T - ref).pow(2).mean().item()
        errs.append(round(e, 6))
        if e < best[2]:
            best = (a, s, e)
    return best[0], best[1], errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--len", type=int, default=512)
    a = ap.parse_args()
    from bench.quant_eval import wikitext_ids
    from engine.tokenizer import ChatTokenizer

    path = model_dir(a.model)
    ids = wikitext_ids(ChatTokenizer(path), "train")
    samples = [torch.tensor(ids[i * a.len:(i + 1) * a.len], device="cuda")
               for i in range(a.samples)]
    model = Qwen2.load(path, "cuda", torch.float16)
    model.use_custom_kernels()
    acts = capture(model, samples)
    scales, report = {}, {}
    for name, x in acts.items():
        key = {"qkv": "qkv.weight", "gate_up": "gate_up.weight", "down": "mlp.down_proj.weight"}
        layer, kind = name.rsplit(".", 1)
        w = model.w[f"{layer}.{key[kind]}"]
        alpha, s, errs = search(x.cuda(), w, a.bits)
        scales[name] = s.cpu()
        report[name] = {"alpha": alpha, "err_rtn": errs[0], "err_best": min(errs)}
        print(name, report[name], flush=True)
    out = Path(f"results/raw/awq-{a.model.split('/')[-1]}-int{a.bits}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scales, out)
    gain = [r["err_rtn"] / max(r["err_best"], 1e-12) for r in report.values()]
    print(f"→ {out}; sai số đầu ra RTN/AWQ trung bình {sum(gain) / len(gain):.2f}×")


if __name__ == "__main__":
    main()
