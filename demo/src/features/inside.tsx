import { useQuery } from '@tanstack/react-query'
import { Bar, CartesianGrid, ComposedChart, Line, XAxis, YAxis } from 'recharts'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { type ChartConfig, ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent } from '@/components/ui/chart'
import { Progress } from '@/components/ui/progress'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { fetchInside, type SeqRow } from '@/lib/api'
import { cn } from '@/lib/utils'

const STATE: Record<SeqRow['state'], { label: string; cls: string }> = {
  prefill: { label: 'Prefill', cls: 'bg-chart-2 text-background' },
  decode: { label: 'Decode', cls: 'bg-chart-1 text-background' },
  waiting: { label: 'Xếp hàng', cls: 'bg-chart-4 text-background' },
}

function Slot({ s }: { s?: SeqRow }) {
  if (!s) return <div className="aspect-square rounded-md border border-dashed" />
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <div
            className={cn(
              'flex aspect-square flex-col items-center justify-center rounded-md text-[10px] leading-tight font-medium tabular-nums',
              STATE[s.state].cls,
            )}
          />
        }
      >
        <span>{s.id}</span>
        <span>{s.state === 'prefill' ? `${s.computed}/${s.prompt}` : `+${s.output}`}</span>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">
        <p className="font-medium">
          {STATE[s.state].label} · {s.kv_blocks} block KV
        </p>
        <p className="opacity-80">…{s.tail || '(chưa có chữ)'}</p>
      </TooltipContent>
    </Tooltip>
  )
}

const stepCfg = {
  decode: { label: 'Chuỗi decode (1 token mỗi chuỗi)', color: 'var(--chart-1)' },
  prefill_tokens: { label: 'Token prefill', color: 'var(--chart-2)' },
  ms: { label: 'Thời gian bước (ms)', color: 'var(--chart-5)' },
} satisfies ChartConfig

export function Inside() {
  const { data } = useQuery({ queryKey: ['inside'], queryFn: fetchInside, refetchInterval: 300, retry: false })
  const maxBatch = data?.max_batch ?? 32
  const running = data?.seqs.filter((s) => s.state !== 'waiting') ?? []
  const waiting = data?.seqs.filter((s) => s.state === 'waiting') ?? []
  const last = data?.steps.at(-1)

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-[2fr_3fr]">
        <Card>
          <CardHeader>
            <CardTitle>
              Batch hiện tại: {running.length}/{maxBatch} chỗ
            </CardTitle>
            <CardDescription>
              Mỗi ô là một chỗ trong một lượt chạy GPU. Cả batch dùng chung một lần đọc trọng số. Rê chuột lên ô để xem
              chuỗi đó đang sinh gì.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-8 gap-1.5">
              {Array.from({ length: maxBatch }, (_, i) => (
                <Slot key={i} s={running[i]} />
              ))}
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              {Object.values(STATE).map((v) => (
                <span key={v.label} className="flex items-center gap-1">
                  <span className={cn('size-3 rounded-sm', v.cls)} /> {v.label}
                </span>
              ))}
            </div>
            <div>
              <p className="mb-2 text-sm font-medium">Hàng đợi: {data?.waiting_total ?? 0} request</p>
              <div className="flex min-h-8 flex-wrap gap-1">
                {waiting.map((s) => (
                  <Badge key={s.id} className={STATE.waiting.cls}>
                    {s.id}
                    {s.preempted ? ' ↺' : ''}
                  </Badge>
                ))}
                {!waiting.length && <span className="text-sm text-muted-foreground">Trống: ai đến cũng được vào batch ngay.</span>}
              </div>
            </div>
            <div>
              <p className="mb-2 text-sm font-medium">
                KV cache: {data?.kv_used ?? 0} / {data?.kv_total ?? 0} block ({data?.block_size ?? 16} token mỗi block)
              </p>
              <Progress value={data?.kv_total ? (100 * (data.kv_used ?? 0)) / data.kv_total : 0} />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Từng bước của engine</CardTitle>
            <CardDescription>
              Mỗi cột là một bước (một lần chạy GPU). Bước có prefill (người mới vào, xử lý cả câu hỏi một lượt) dài hơn
              bước chỉ có decode.
              {last && (
                <>
                  {' '}
                  Bước #{last.step}: {last.batch} chuỗi, {last.prefill_tokens} token prefill, {last.ms} ms.
                </>
              )}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer config={stepCfg} className="h-72 w-full">
              <ComposedChart data={data?.steps ?? []}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="step" tickLine={false} axisLine={false} minTickGap={30} />
                <YAxis yAxisId="n" width={40} tickLine={false} axisLine={false} />
                <YAxis yAxisId="ms" orientation="right" width={40} tickLine={false} axisLine={false} unit="ms" />
                <ChartTooltip content={<ChartTooltipContent />} />
                <ChartLegend content={<ChartLegendContent />} />
                <Bar yAxisId="n" dataKey="decode" stackId="a" fill="var(--color-decode)" isAnimationActive={false} />
                <Bar yAxisId="n" dataKey="prefill_tokens" stackId="b" fill="var(--color-prefill_tokens)" isAnimationActive={false} />
                <Line yAxisId="ms" dataKey="ms" stroke="var(--color-ms)" dot={false} isAnimationActive={false} />
              </ComposedChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Từng request</CardTitle>
          <CardDescription>
            Prefill: đang tính câu hỏi (đã tính / tổng token). Decode: mỗi bước thêm đúng 1 token. Block KV tăng dần theo
            độ dài, trả lại ngay khi xong. ↺ là bị preempt: thiếu bộ nhớ nên bị đẩy về hàng đợi và tính lại sau.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ScrollArea className="h-96">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Request</TableHead>
                  <TableHead>Trạng thái</TableHead>
                  <TableHead className="text-right">Câu hỏi</TableHead>
                  <TableHead className="w-48">Đã sinh / tối đa</TableHead>
                  <TableHead className="text-right">Block KV</TableHead>
                  <TableHead className="text-right">Chờ token đầu</TableHead>
                  <TableHead>Đang viết</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {(data?.seqs ?? []).map((s) => (
                  <TableRow key={s.id}>
                    <TableCell className="font-mono">
                      {s.id}
                      {s.preempted ? ` ↺${s.preempted}` : ''}
                    </TableCell>
                    <TableCell>
                      <Badge className={STATE[s.state].cls}>{STATE[s.state].label}</Badge>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {s.state === 'prefill' ? `${s.computed}/${s.prompt}` : s.prompt}
                      {s.cached ? <span className="text-muted-foreground"> ({s.cached} từ cache)</span> : null}
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <Progress className="flex-1" value={(100 * s.output) / s.max_tokens} />
                        <span className="w-16 text-right text-xs tabular-nums">
                          {s.output}/{s.max_tokens}
                        </span>
                      </div>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{s.kv_blocks}</TableCell>
                    <TableCell className="text-right tabular-nums">{s.ttft_ms != null ? `${s.ttft_ms} ms` : '–'}</TableCell>
                    <TableCell className="max-w-md truncate text-xs text-muted-foreground">{s.tail}</TableCell>
                  </TableRow>
                ))}
                {!data?.seqs.length && (
                  <TableRow>
                    <TableCell colSpan={7} className="text-center text-muted-foreground">
                      Engine đang rảnh. Bấm Bắt đầu ở tab Chạy trực tiếp để bơm tải.
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </ScrollArea>
        </CardContent>
      </Card>
    </div>
  )
}
