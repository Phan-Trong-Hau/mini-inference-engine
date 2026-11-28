import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'

const LAYERS = [
  { name: 'Client OpenAI / AIP-01 Gateway', what: 'HTTP + SSE streaming. Gateway chuyển sang model dự phòng khi engine trả 429.' },
  { name: 'Server (FastAPI, asyncio)', what: 'Kiểm tham số, tokenize, hàng đợi có giới hạn (đầy thì 429), huỷ khi client ngắt.' },
  { name: 'Scheduler', what: 'Mỗi bước: nhận request mới, trộn prefill với decode, chia prompt dài, preempt khi thiếu bộ nhớ.' },
  { name: 'KV cache phân trang', what: 'Block 16 token cấp phát như bộ nhớ ảo; prefix cache dạng radix tree dùng chung tiền tố.' },
  { name: 'Model runner', what: 'Qwen2 tự viết, CUDA Graphs cho bước decode, sampling ngay trên GPU (1 lần đồng bộ mỗi bước).' },
  { name: 'Kernel CUDA C++ tự viết', what: 'GEMV, GEMM half2, attention kiểu FlashAttention và paged decode, RMSNorm, INT8/INT4.' },
]

const CHAPTERS = [
  {
    tag: 'v0.1',
    title: 'Đo phần cứng trước khi viết code',
    body: 'Microbenchmark tự viết cho ra trần của máy: 188,5 GB/s. Một bước decode không thể nhanh hơn 5,27 ms. Bản PyTorch thuần mất 19 ms.',
    result: 'Reduction 99,7% trần, GEMV 93–99% trần, continuous batching 3,46×',
  },
  {
    tag: 'v0.1',
    title: 'Phát hiện: cuBLAS fp16 chậm 33 lần',
    body: 'Với nhiều hơn một hàng, cuBLAS chọn đường Tensor Core mà GTX 1650 không thực sự có. Phải tự viết GEMV cho batch nhỏ (ADR-0002).',
    result: 'Lý do chính cho mọi con số phía sau',
  },
  {
    tag: 'v0.2',
    title: 'Đưa kernel vào đường nóng',
    body: 'GEMM half2, attention prefill kiểu FlashAttention, paged decode attention, fusion, CUDA Graphs. Số kernel mỗi bước từ 1 054 xuống 237.',
    result: 'Decode 6,3 ms (83% trần), prefill 512 token 1 189 → 168 ms',
  },
  {
    tag: 'v0.3',
    title: 'Lượng tử hoá và thuật toán phục vụ',
    body: 'INT4 giải nén bằng lop3, prefix cache radix tree, chunked prefill, speculative decoding, JSON có ràng buộc.',
    result: 'Qwen 3B INT4 chạy trong 1,56 GB; prefix cache giảm chờ token đầu 86%',
  },
  {
    tag: 'v1.0',
    title: 'So sánh công bằng và vận hành thật',
    body: 'Đo cạnh llama.cpp, Ollama, vLLM với cùng tải. Cắm vào gateway, tiêm lỗi, chạy liên tục 8 giờ.',
    result: '291 tok/s vs 70–173; 26 086 request, 0 lỗi',
  },
]

const NOT_MET = [
  'Speculative decoding 1,21× (mục tiêu 1,3×)',
  'CUDA Graphs −18% (mục tiêu −30%)',
  'Decode attention 56% băng thông (mục tiêu 60%)',
  'Tensor Core và 2 GPU thật: cần GPU thuê, chỉ làm lý thuyết và mô phỏng',
]

export function Story() {
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <Card className="lg:col-span-1">
        <CardHeader>
          <CardTitle>Kiến trúc</CardTitle>
          <CardDescription>Một request đi từ trên xuống dưới</CardDescription>
        </CardHeader>
        <CardContent className="space-y-2">
          {LAYERS.map((l, i) => (
            <div key={l.name}>
              <div className="rounded-lg border bg-muted/40 p-3">
                <p className="font-medium">{l.name}</p>
                <p className="text-sm text-muted-foreground">{l.what}</p>
              </div>
              {i < LAYERS.length - 1 && <p className="text-center text-muted-foreground">↓</p>}
            </div>
          ))}
        </CardContent>
      </Card>
      <Card className="lg:col-span-2">
        <CardHeader>
          <CardTitle>52 tuần, 24 khối</CardTitle>
          <CardDescription>Luân phiên viết kernel CUDA và cắm kernel đó vào engine để đo trong tải thật</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {CHAPTERS.map((c) => (
            <div key={c.title} className="flex gap-3">
              <Badge className="h-fit shrink-0">{c.tag}</Badge>
              <div>
                <p className="font-medium">{c.title}</p>
                <p className="text-sm text-muted-foreground">{c.body}</p>
                <p className="text-sm font-medium text-primary">{c.result}</p>
              </div>
            </div>
          ))}
          <Separator />
          <div>
            <p className="mb-2 font-medium">Chưa đạt, ghi rõ thay vì giấu</p>
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
              {NOT_MET.map((x) => (
                <li key={x}>{x}</li>
              ))}
            </ul>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
