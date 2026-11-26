# Tài liệu đọc theo khối

Ưu tiên đọc ít mà kỹ. Mỗi tài liệu đọc xong ghi 5 dòng vào docs/notes/.

## Nền tảng (đọc dần cả năm)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj), bản 4: sách chính cho mạch CUDA
- CUDA C++ Programming Guide và CUDA C++ Best Practices Guide (NVIDIA)
- Tài liệu Nsight Compute: Kernel Profiling Guide

| Khối | Đọc |
|---|---|
| 1 | Vaswani et al. 2017 “Attention Is All You Need” (mục 3); Jay Alammar “The Illustrated Transformer”; báo cáo kỹ thuật Qwen2; RoFormer (RoPE); GQA (Ainslie et al. 2023) |
| 2 | PMPP ch. 1–5; Jia et al. “Dissecting the NVIDIA Turing T4 GPU via Microbenchmarking”; Williams et al. “Roofline” (2009) |
| 3 | Gil Tene “How NOT to Measure Latency” (coordinated omission); Holtzman et al. (nucleus sampling) |
| 4 | Mark Harris “Optimizing Parallel Reduction in CUDA”; PMPP ch. 10; Milakov & Gimelshein “Online normalizer calculation for softmax” |
| 5 | Kwon et al. 2023 “PagedAttention” (vLLM); Yu et al. 2022 “Orca” |
| 6 | PMPP ch. 6 (hiệu năng); blog/ghi chú về GEMV memory-bound |
| 7 | Tài liệu OpenAI API (chat completions, streaming); Google SRE Book ch. 6 (giám sát) |
| 8 | Simon Boehm “How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance”; CUTLASS docs (GEMM hierarchy) |
| 9 | NVIDIA “Getting Started with CUDA Graphs”; tài liệu Nsight Systems |
| 10 | Dao et al. 2022 “FlashAttention”; bài “Flash-Decoding for long-context inference” |
| 12 | Tillet et al. 2019 “Triton”; tutorial Triton chính thức |
| 13–14 | Dettmers “LLM.int8()”; Frantar et al. “GPTQ”; Lin et al. “AWQ”; Kim et al. “Who Says Elephants Can't Run” (lop3 dequant, FasterTransformer) |
| 15 | Bài về radix select / top-k trên GPU; Philox (Salmon et al. “Parallel random numbers: as easy as 1, 2, 3”) |
| 16 | Zheng et al. “SGLang” (RadixAttention); Agrawal et al. “Sarathi-Serve” (chunked prefill) |
| 18 | Leviathan et al. 2023 “Fast Inference from Transformers via Speculative Decoding”; Willard & Louf “Efficient Guided Generation” (Outlines) |
| 19 | Dao 2023 “FlashAttention-2”; Shah et al. 2024 “FlashAttention-3”; PTX ISA (mma, ldmatrix) |
| 20 | Mã nguồn vLLM (scheduler), SGLang (radix cache), llama.cpp (ggml-cuda) |
| 21 | Shoeybi et al. “Megatron-LM”; tài liệu NCCL; Thakur et al. (collective algorithms) |
| 24 | Chip Huyen “Designing Machine Learning Systems” (chương serving); các bài phỏng vấn system design inference |

Tên tài liệu ghi theo trí nhớ của người lập kế hoạch: kiểm lại tên và đường dẫn khi bắt đầu từng khối.
