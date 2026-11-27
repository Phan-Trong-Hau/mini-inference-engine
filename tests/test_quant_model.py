"""Khối 14: model lượng tử trong engine.

Lượng tử hoá ĐỔI đầu ra so với HF — không so token với HF ở đây (chất lượng đo bằng perplexity,
bench/quant_eval.py). Điều test được chính xác: đường chạy lượng tử (GEMV INT4/INT8, giải nén +
GEMM, embedding giải nén) cho cùng kết quả với một model fp16 mang SẴN trọng số đã giải nén Ŵ.
"""

import pytest
import torch

from engine import ops
from engine.engine import EngineConfig, LLMEngine
from engine.kv_cache import KVCache
from engine.model import AttnMeta, Qwen2
from engine.sampling import SamplingParams
from quant.pack import QWeight

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module", params=[4, 8])
def qmodel(request, path):
    m = Qwen2.load_quantized(path, request.param)
    m.use_custom_kernels()
    yield m
    del m
    torch.cuda.empty_cache()


def _deq(v: QWeight) -> torch.Tensor:
    # kernel giải nén đã được test khớp TỪNG BIT với tham chiếu torch (test_qgemv.py);
    # tham chiếu torch cần int64 trung gian ~1 GiB cho lm_head → OOM
    return ops.dequant_int4(v.q, v.sz, v.group) if v.bits == 4 else ops.dequant_int8(v.q, v.s)


def _dequant_twin(qm: Qwen2) -> Qwen2:
    w = {k: (_deq(v) if isinstance(v, QWeight) else v) for k, v in qm.w.items()}
    if qm.w["embed_tokens.weight"] is qm.w["lm_head.weight"]:
        w["embed_tokens.weight"] = w["lm_head.weight"]
    twin = Qwen2(qm.cfg, w)
    twin.use_custom_kernels()
    return twin


def _logits(model, ids):
    n = len(ids)
    kv = KVCache(model.cfg, n // 16 + 1, 16, model.device, torch.float16)
    meta = AttnMeta.build_paged([(n, n, list(range(n // 16 + 1)))], 16, model.device)
    t = torch.tensor(ids, device="cuda")
    return model.forward(t, torch.arange(n, device="cuda"), meta, kv.k, kv.v)


@pytest.mark.parametrize("n", [5, 24, 100])  # 5/24: GEMV lượng tử; 100: giải nén + GEMM
def test_quantized_path_matches_dequant_twin(qmodel, n):
    twin = _dequant_twin(qmodel)
    ids = list(range(1000, 1000 + n))
    a, b = _logits(qmodel, ids), _logits(twin, ids)
    assert (a - b).abs().max().item() < 0.25  # logits cỡ ±20; sai khác do thứ tự cộng/HFMA2
    # argmax trùng, trừ khi hai token gần như hoà (bẫy khối 18: INT8 rows đổi thứ tự cộng →
    # với id tổng hợp 1000..1004, top-1 và top-2 cách nhau ~0,004)
    ia = int(a.argmax())
    assert ia == int(b.argmax()) or float(b.max() - b.view(-1)[ia]) < 0.05
    del twin, a, b
    torch.cuda.empty_cache()


def test_quantized_weights_smaller(qmodel, path):
    nb = qmodel.weight_nbytes()
    limit = 0.62 if qmodel.quant == "int8" else 0.36  # so với ~988 MB fp16
    assert nb < limit * 988e6
    assert qmodel.w["embed_tokens.weight"] is qmodel.w["lm_head.weight"]  # gắn: một bản


def test_quantized_graph_equals_eager(qmodel):
    outs = []
    for graphs in (True, False):
        eng = LLMEngine(EngineConfig(model=MODEL, num_blocks=128, max_batch=4,
                                     use_cuda_graphs=graphs), model=qmodel)
        p = eng.tokenizer.encode_chat([{"role": "user", "content": "Kể tên ba con sông."}])
        s = eng.generate([p, p[:7]], SamplingParams(max_tokens=24, ignore_eos=True))
        outs.append([x.output_ids for x in s])
        del eng
    assert outs[0] == outs[1]


def test_identity_awq_scales_equal_rtn(path):
    cfg_layers = 2
    ones = {f"layers.{i}.{k}": torch.ones(896 if k != "down" else 4864)
            for i in range(cfg_layers) for k in ("qkv", "gate_up", "down")}
    a = Qwen2.load_quantized(path, 4, awq_scales=ones)
    b = Qwen2.load_quantized(path, 4)
    for k in ("layers.0.qkv.weight", "layers.1.mlp.down_proj.weight", "layers.1.gate_up.weight"):
        assert torch.equal(a.w[k].q, b.w[k].q) and torch.equal(a.w[k].sz, b.w[k].sz)
    del a, b
    torch.cuda.empty_cache()
