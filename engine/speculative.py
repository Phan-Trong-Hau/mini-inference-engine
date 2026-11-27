"""Speculative decoding (khối 18): model nháp nhỏ đoán k token, model đích kiểm một lượt.

Leviathan et al. 2023 / Chen et al. 2023. Với một chuỗi (batch 1):
  1. Nháp sinh d₁..d_k, mỗi d_i ~ q_i (phân phối của nháp tại vị trí i).
  2. Đích tính p₁..p_{k+1} cho cả k+1 vị trí trong MỘT lượt forward (byte trọng số đọc một lần —
     decode memory-bound nên kiểm k+1 token tốn gần bằng sinh 1 token).
  3. Với i = 1..k: nhận d_i với xác suất min(1, p_i(d_i)/q_i(d_i)); từ chối lần đầu thì rút từ
     chuẩn hoá(max(0, p_i − q_i)) rồi dừng; nhận hết thì rút thêm một token từ p_{k+1}.
  Định lý: token ra có ĐÚNG phân phối p (không xấp xỉ). Greedy: nhận khi d_i = argmax p_i.

Mẹo kiểm bằng CUDA Graph decode: k+1 token của MỘT chuỗi được đưa vào graph decode như k+1
"hàng" riêng — hàng j có token ở vị trí L+j, ngữ cảnh L+j+1, DÙNG CHUNG block table. Mỗi layer
ghi K/V của mọi hàng TRƯỚC khi chạy attention (kernel rope_kv_write rồi attn_decode), nên hàng j
thấy đúng K/V của các token trước nó → attention nhân quả chính xác. Mỗi hàng đi qua đúng kernel
decode như khi đích tự sinh từng token (GEMV mỗi hàng cộng cùng thứ tự với M = 1, attention decode
cùng ctx) → greedy của speculative trùng TỪNG TOKEN với đích chạy một mình.

Quản lý KV: mỗi model một pool riêng, chuỗi dùng block 0..n liên tiếp. Token bị từ chối không cần
"xoá": K/V của chúng nằm ở vị trí ≥ độ dài hợp lệ, sẽ bị ghi đè ở lượt sau (độ dài hợp lệ là
thứ quyết định attention đọc tới đâu).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from engine.graphs import DecodeGraphs
from engine.kv_cache import KVCache
from engine.model import AttnMeta, Qwen2


@dataclass
class _Row:  # “chuỗi” tối thiểu mà DecodeGraphs.run cần
    tok: int
    total_len: int
    block_table: list[int]

    @property
    def all_ids(self):
        return [self.tok]


class PagedLM:
    """Một model + pool KV riêng cho MỘT chuỗi + graph decode (khối 9/11)."""

    def __init__(self, model: Qwen2, max_len: int, block_size: int = 16, max_rows: int = 8):
        self.model = model
        self.bs = block_size
        nb = -(-max_len // block_size) + 1
        self.kv = KVCache(model.cfg, nb, block_size, model.device, torch.float16)
        self.table = self.kv.allocator.allocate(nb)
        # bucket 1..8: kiểm k+1 = 5 token không bị đệm lên 8 hàng (đo: 10,9 → 19,7 ms ở 1.5B)
        self.graphs = DecodeGraphs(model, self.kv, max_rows, nb * block_size, ctx_paged=True,
                                   batch_buckets=tuple(range(1, max_rows + 1)))
        self.len = 0  # số token đã có K/V hợp lệ

    def prefill(self, ids: list[int]) -> torch.Tensor:
        """K/V cho ids (từ đầu); trả logits token cuối [V]."""
        n = len(ids)
        meta = AttnMeta.build_paged([(n, n, self.table)], self.bs, self.model.device)
        dev = self.model.device
        logits = self.model.forward(torch.tensor(ids, device=dev), torch.arange(n, device=dev),
                                    meta, self.kv.k, self.kv.v)
        self.len = n
        return logits[0]

    def extend(self, toks: list[int] | None = None, dev: torch.Tensor | None = None
               ) -> torch.Tensor:
        """Đưa các token tiếp theo (vị trí self.len…) qua graph decode, mỗi token một hàng.
        toks: list CPU; hoặc dev: tensor GPU [n] (không đồng bộ CPU). Trả logits [n, V]."""
        n = len(toks) if toks is not None else dev.numel()
        rows = [_Row(0 if toks is None else toks[j], self.len + j + 1, self.table)
                for j in range(n)]
        out = self.graphs.run(rows, ids_dev=dev)
        self.len += n
        return out


def _probs(logits: torch.Tensor, temp: float) -> torch.Tensor:
    return torch.softmax(logits.float() / temp, dim=-1)


def accept_reject(p: torch.Tensor, q: torch.Tensor, draft: torch.Tensor,
                  gen: torch.Generator) -> tuple[int, int]:
    """p [k+1, V] (đích), q [k, V] (nháp), draft [k] token nháp. Trả (số token nhận j, token
    cuối x): kết quả là draft[:j] + [x]. Một lần đồng bộ cho cả k token."""
    k = draft.numel()
    idx = torch.arange(k, device=p.device)
    pd, qd = p[idx, draft], q[idx, draft]
    u = torch.rand(k, device=p.device, generator=gen)
    ok = u < (pd / qd.clamp_min(1e-20)).clamp(max=1.0)
    rej = (~ok).nonzero()
    j = int(rej[0]) if rej.numel() else k
    if j < k:
        r = (p[j] - q[j]).clamp_min(0)
        s = r.sum()
        r = r / s if s > 0 else p[j]  # p = q (s = 0): không thể từ chối; phòng thủ
        x = int(torch.multinomial(r, 1, generator=gen))
    else:
        x = int(torch.multinomial(p[k], 1, generator=gen))
    return j, x


@dataclass
class SpecResult:
    tokens: list[int]
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    seconds: float = 0.0
    prefill_s: float = 0.0  # gồm prefill đích (+ nháp) và token đầu
    per_round_accepted: list[int] = field(default_factory=list)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


class SpeculativeDecoder:
    def __init__(self, target: Qwen2, draft: Qwen2, max_len: int = 2048):
        if target.cfg.vocab_size != draft.cfg.vocab_size:
            raise ValueError("đích và nháp phải cùng tokenizer/vocab")
        self.t = PagedLM(target, max_len)
        self.d = PagedLM(draft, max_len)
        self.max_len = max_len

    @torch.inference_mode()
    def generate(self, prompt: list[int], max_tokens: int, k: int = 4, temperature: float = 0.0,
                 seed: int = 0, eos: tuple[int, ...] = ()) -> SpecResult:
        if not 1 <= k <= 7:
            raise ValueError("k phải trong 1..7 (k+1 hàng ≤ bucket 8 của graph)")
        if len(prompt) + max_tokens + k + 2 > self.max_len:
            raise ValueError("vượt max_len")
        gen = torch.Generator(device=self.t.model.device).manual_seed(seed)
        greedy = temperature == 0
        t0 = time.perf_counter()
        lt = self.t.prefill(prompt)
        self.d.prefill(prompt)
        first = int(lt.argmax()) if greedy else int(torch.multinomial(_probs(lt, temperature), 1,
                                                                      generator=gen))
        ids = list(prompt) + [first]
        res = SpecResult(tokens=[first])
        torch.cuda.synchronize()
        res.prefill_s = time.perf_counter() - t0
        while len(res.tokens) < max_tokens and first not in eos:
            # 1. nháp: đuổi kịp các token chưa có K/V (1 hoặc 2), rồi sinh k token. Token nháp ở
            #    lại trên GPU và đi thẳng vào graph bước sau (bản đầu: int(token) mỗi bước = một
            #    lần CPU chờ GPU, ~1 ms/vòng)
            pending = ids[self.d.len:]
            ql = self.d.extend(pending)[-1:]
            drafts, qs = [], []
            for i in range(k):
                qi = ql[0]
                if greedy:
                    di = qi.argmax().view(1)
                else:
                    pr = _probs(qi, temperature)
                    qs.append(pr)
                    di = torch.multinomial(pr, 1, generator=gen)
                drafts.append(di)
                if i + 1 < k:
                    ql = self.d.extend(dev=di)
            draft = torch.cat(drafts)
            # 2. đích kiểm k+1 vị trí một lượt (graph decode, k+1 hàng), đầu vào từ GPU
            base = len(ids) - 1
            self.t.len = base
            last = torch.tensor([ids[-1]], device=draft.device)
            pl = self.t.extend(dev=torch.cat([last, draft]))  # [k+1, V]
            # 3. nhận / từ chối — một lần đồng bộ mỗi vòng
            if greedy:
                am = pl.argmax(-1)
                bad = (draft != am[:k]).nonzero()
                pack = torch.cat([am, draft]).tolist()
                am, dl = pack[:k + 1], pack[k + 1:]
                j = int(bad[0]) if bad.numel() else k
                x = am[j]
            else:
                j, x = accept_reject(_probs(pl, temperature), torch.stack(qs), draft, gen)
                dl = draft.tolist()
            new = dl[:j] + [x]
            n_old = len(ids)
            ids += new
            self.t.len = len(ids) - 1  # K/V hợp lệ: tới token trước token cuối
            self.d.len = n_old + min(j, k - 1)
            res.rounds += 1
            res.drafted += k
            res.accepted += j
            res.per_round_accepted.append(j)
            for tkn in new:
                res.tokens.append(tkn)
                if tkn in eos or len(res.tokens) >= max_tokens:
                    break
            if res.tokens[-1] in eos:
                break
        torch.cuda.synchronize()
        res.tokens = res.tokens[:max_tokens]
        res.seconds = time.perf_counter() - t0
        return res

    @torch.inference_mode()
    def generate_target_only(self, prompt: list[int], max_tokens: int, temperature: float = 0.0,
                             seed: int = 0, eos: tuple[int, ...] = ()) -> SpecResult:
        """Đích tự sinh từng token qua đúng đường graph decode (chuẩn so sánh tốc độ + greedy)."""
        gen = torch.Generator(device=self.t.model.device).manual_seed(seed)
        t0 = time.perf_counter()
        lt = self.t.prefill(prompt)
        out = []
        pf = None
        while True:
            tok = int(lt.argmax()) if temperature == 0 else int(
                torch.multinomial(_probs(lt, temperature), 1, generator=gen))
            out.append(tok)
            if pf is None:
                pf = time.perf_counter() - t0
            if len(out) >= max_tokens or tok in eos:
                break
            lt = self.t.extend([tok])[0]
        torch.cuda.synchronize()
        return SpecResult(tokens=out, seconds=time.perf_counter() - t0, prefill_s=pf)
