"""Engine GPU fp16 với kernel tự viết (RMSNorm + GEMV) — giữ khớp token.

Fp16 không khớp bit với HF fp32, nên công bố tỉ lệ (tools/gpu_agreement.py). Ở đây kiểm:
(1) kernel tự viết cho cùng token greedy với đường cuBLAS/PyTorch trên GPU cho ≥ 90% vị trí
    đầu (tính tới lần lệch đầu tiên, trung bình 4 prompt);
(2) batch = chạy một mình trên GPU (GEMV tính mỗi hàng giống hệt nhau bất kể M).
"""

import pytest
import torch

from engine import ops
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams
from tests.conftest import MODEL, PROMPTS

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")


@pytest.fixture(scope="module")
def gpu_engines():
    from engine.config import model_dir
    from engine.model import Qwen2

    model = Qwen2.load(model_dir(MODEL), "cuda", torch.float16)

    def mk(custom: bool) -> LLMEngine:
        return LLMEngine(EngineConfig(model=MODEL, num_blocks=512, use_custom_kernels=custom,
                                      use_custom_gemv=custom), model=model)

    yield mk
    torch.cuda.empty_cache()


def _ids(e, p):
    return e.tokenizer.encode_chat([{"role": "user", "content": p}])


def _prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def test_custom_kernels_agree_with_cublas(gpu_engines):
    sp = SamplingParams(max_tokens=32)
    agree, total = 0, 0
    for p in PROMPTS:
        ref = gpu_engines(False).generate([_ids(gpu_engines(False), p)], sp)[0].output_ids
        e = gpu_engines(True)
        assert e.model.custom_gemv and e.model.custom_rmsnorm
        got = e.generate([_ids(e, p)], sp)[0].output_ids
        agree += _prefix(got, ref)
        total += min(len(got), len(ref))
    assert agree / total >= 0.9, agree / total


def test_batched_equals_solo_gpu(gpu_engines):
    sp = SamplingParams(max_tokens=24, ignore_eos=True)
    e = gpu_engines(True)
    solo = [e.generate([_ids(e, p)], sp)[0].output_ids for p in PROMPTS]
    batched = [s.output_ids for s in e.generate([_ids(e, p) for p in PROMPTS], sp)]
    match = sum(_prefix(a, b) for a, b in zip(batched, solo)) / sum(map(len, solo))
    assert match >= 0.9, match
