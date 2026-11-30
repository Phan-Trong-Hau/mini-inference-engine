import { CartesianGrid, Line, LineChart, XAxis, YAxis } from 'recharts'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from '@/components/ui/chart'
import type { Point } from '@/hooks/use-live-stats'
import type { Stats } from '@/lib/api'
import { batching, decodeByBatch } from '@/lib/results'
import { StatCard } from './stat-card'

const ttftCfg = {
  ttftP50: { label: 'p50', color: 'var(--chart-1)' },
  ttftP99: { label: 'p99', color: 'var(--chart-5)' },
} satisfies ChartConfig
const tpotCfg = {
  tpotP50: { label: 'p50', color: 'var(--chart-2)' },
  tpotP99: { label: 'p99', color: 'var(--chart-4)' },
} satisfies ChartConfig

const f = (x: number | null | undefined, unit: string, d = 0) => (x == null ? '–' : `${x.toFixed(d)} ${unit}`)
const s2ms = (x: number | null | undefined) => (x == null ? null : x * 1000)

function LatencyChart({
  title,
  desc,
  cfg,
  data,
  keys,
}: {
  title: string
  desc: string
  cfg: ChartConfig
  data: Point[]
  keys: [keyof Point, keyof Point]
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{desc}</CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={cfg} className="h-52 w-full">
          <LineChart data={data}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="t" tickLine={false} axisLine={false} unit="s" minTickGap={40} />
            <YAxis width={65} tickLine={false} axisLine={false} unit="ms" />
            <ChartTooltip content={<ChartTooltipContent />} />
            <ChartLegend content={<ChartLegendContent />} />
            {keys.map((k) => (
              <Line
                key={k}
                dataKey={k}
                stroke={`var(--color-${k})`}
                dot={false}
                connectNulls
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ChartContainer>
      </CardContent>
    </Card>
  )
}

/** Report động: tính từ request vừa xong trong 60 s gần nhất (server: /v1/demo/stats → window). */
export function LiveReport({ stats, history }: { stats?: Stats; history: Point[] }) {
  const w = stats?.window
  const recent = history.slice(-10)
  const tokS = recent.length ? recent.reduce((a, p) => a + p.tokS, 0) / recent.length : 0
  const running = stats?.running ?? 0
  // Số đã ghi gần nhất với batch hiện tại, để so "đang chạy" với "đã đo"
  const ref = decodeByBatch.reduce((best, d) => {
    const b = +d.batch.slice(2)
    return Math.abs(b - running) < Math.abs(+best.batch.slice(2) - running) ? d : best
  }, decodeByBatch[0])
  const errors = (stats?.load.failed ?? 0) + (w?.aborted ?? 0)

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-lg font-semibold">Thời gian thực</h2>
        <Badge variant="outline">60 giây gần nhất · {w?.finished ?? 0} request xong</Badge>
        {!stats && <Badge variant="destructive">Engine chưa chạy</Badge>}
      </div>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
        <StatCard label="Thông lượng" value={`${tokS.toFixed(0)} tok/s`} hint={`${f(w?.req_per_s, 'request/s', 2)}`} />
        <StatCard
          label="Chờ token đầu p50 / p99"
          value={`${f(s2ms(w?.ttft_p50), '')}/ ${f(s2ms(w?.ttft_p99), 'ms')}`}
          hint="Từ lúc request tới tới token đầu"
        />
        <StatCard
          label="Mỗi token p50 / p99"
          value={`${f(s2ms(w?.tpot_p50), '', 1)}/ ${f(s2ms(w?.tpot_p99), 'ms', 1)}`}
          hint="Khoảng cách giữa hai token"
        />
        <StatCard
          label="Trọn request p50 / p99"
          value={`${f(w?.e2e_p50, '', 1)}/ ${f(w?.e2e_p99, 's', 1)}`}
          hint={`Trung bình ${f(w?.out_tokens_mean, 'token')}`}
        />
        <StatCard label="Bị từ chối 429 (tổng)" value={`${w?.rejected_total ?? 0}`} hint="Hàng đợi đầy (256)" />
        <StatCard label="Huỷ / lỗi" value={`${errors}`} hint="Client ngắt hoặc lỗi" />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <LatencyChart
          title="Chờ token đầu (TTFT)"
          desc="Tăng khi có hàng đợi: request phải chờ chỗ trong batch"
          cfg={ttftCfg}
          data={history}
          keys={['ttftP50', 'ttftP99']}
        />
        <LatencyChart
          title="Thời gian mỗi token (TPOT)"
          desc="Tăng theo kích thước batch: mỗi bước gánh nhiều chuỗi hơn"
          cfg={tpotCfg}
          data={history}
          keys={['tpotP50', 'tpotP99']}
        />
      </div>
      <Card>
        <CardHeader>
          <CardTitle>So với số đã đo</CardTitle>
          <CardDescription>
            Đang chạy {running} chuỗi trong batch. Số đã ghi gần nhất là {ref.batch}: {ref.tokS.toFixed(0)} tok/s,{' '}
            {ref.stepMs} ms mỗi bước (chỉ decode, ngữ cảnh 200). Tải demo có trộn prefill và câu trả lời dài ngắn khác
            nhau, nên thường thấp hơn một chút.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap gap-2">
          <Badge variant="secondary">Bây giờ: {tokS.toFixed(0)} tok/s</Badge>
          <Badge variant="secondary">
            Đã ghi ({ref.batch}): {ref.tokS.toFixed(0)} tok/s
          </Badge>
          <Badge variant="secondary">Tuần tự đã ghi: {batching.sequential.toFixed(0)} tok/s</Badge>
          <Badge variant="secondary">Continuous batching đã ghi: {batching.continuous.toFixed(0)} tok/s</Badge>
        </CardContent>
      </Card>
    </div>
  )
}
