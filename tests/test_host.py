"""Khối 17: dựng đầu vào graph decode bằng C++ (csrc/host/decode_inputs.cpp)."""

import pytest
import torch

from engine import ops

gpu = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")


def test_fill_decode_inputs_matches_python():
    h = ops.host()
    B, nb, bs, db, ds = 4, 3, 16, 99, 99 * 16
    ids = torch.zeros(B, dtype=torch.long)
    pos, slot = torch.zeros_like(ids), torch.zeros_like(ids)
    bt = torch.zeros(B, nb, dtype=torch.int32)
    lens = torch.zeros(B, dtype=torch.int32)
    tables = [[5, 7], [2, 3, 4, 8]]  # chuỗi 2 có block table dài hơn nb: cắt
    h.fill_decode_inputs([11, 22], [20, 35], tables, bs, db, ds, ids, pos, slot, bt, lens)
    assert ids.tolist() == [11, 22, 0, 0]
    assert pos.tolist() == [19, 34, 0, 0]
    assert slot.tolist() == [7 * 16 + 3, 4 * 16 + 2, ds, ds]
    assert bt.tolist() == [[5, 7, db], [2, 3, 4], [db] * 3, [db] * 3]
    assert lens.tolist() == [20, 35, 1, 1]
    with pytest.raises(RuntimeError):  # block table thiếu block chứa token mới
        h.fill_decode_inputs([1], [40], [[1]], bs, db, ds, ids, pos, slot, bt, lens)
    with pytest.raises(RuntimeError):  # nhiều chuỗi hơn bucket
        h.fill_decode_inputs([1] * 5, [1] * 5, [[1]] * 5, bs, db, ds, ids, pos, slot, bt, lens)


@gpu
def test_engine_host_cpp_same_tokens():
    from engine.engine import EngineConfig, LLMEngine
    from engine.sampling import SamplingParams

    outs = []
    model = None
    for cpp in (True, False):
        eng = LLMEngine(EngineConfig(num_blocks=256, max_batch=8, host_cpp=cpp), model=model)
        model = eng.model
        ps = [eng.tokenizer.encode("GPU " * n) for n in (3, 20, 41)]
        outs.append([s.output_ids for s in eng.generate(ps, SamplingParams(max_tokens=40,
                                                                          ignore_eos=True))])
        assert eng.graphs.replays > 0
        del eng
    assert outs[0] == outs[1]
