"""Chạy dưới Nsight Systems để xem dòng thời gian một bước prefill và các bước decode (khối 9).

nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o results/raw/step-eager \\
    uv run python -m tools.nsys_step --no-graphs
nsys stats --report cuda_gpu_kern_sum,nvtx_sum results/raw/step-eager.nsys-rep

Chỉ vùng giữa cudaProfilerStart/Stop được ghi (bỏ phần nạp model, biên dịch).
"""

import argparse

import torch

from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--no-gemm", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--sample", action="store_true", help="temperature 0.8, top_p 0.9 (khối 15)")
    ap.add_argument("--no-gpu-sampling", action="store_true")
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(max_batch=32, use_cuda_graphs=not a.no_graphs,
                                 use_custom_gemm=not a.no_gemm,
                                 use_gpu_sampling=not a.no_gpu_sampling))
    kw = {"temperature": 0.8, "top_p": 0.9, "seed": 1} if a.sample else {}
    p = eng.tokenizer.encode("hello " * a.prompt_tokens)[: a.prompt_tokens]
    for _ in range(3):  # khởi động + ghi graph trước vùng đo
        eng.generate([p] * a.batch, SamplingParams(max_tokens=12, ignore_eos=True, **kw))
    eng.model.nvtx = True
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(a.batch):
        eng.add_request(list(p), SamplingParams(max_tokens=9, ignore_eos=True, **kw))
    while eng.has_work():
        eng.step()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
