import { Bar, BarChart, CartesianGrid, Cell, LabelList, Line, LineChart, ReferenceDot, XAxis, YAxis } from 'recharts'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from '@/components/ui/chart'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { atRate, batching, ceilings, decodeByBatch, decodeIntensity, soak, soakRows, thermalRows } from '@/lib/results'
import { StatCard } from './stat-card'

const fmt = (x: number, d = 0) => x.toLocaleString('vi-VN', { maximumFractionDigits: d, minimumFractionDigits: d })

// ---------- Roofline ----------
const bw = ceilings.dram_GBps
const roof = Array.from({ length: 49 }, (_, i) => {
  const I = 2 ** (-2 + i * 0.25) // 0,25 → 1 024 FLOP/byte
  return { I, fp16: Math.min(ceilings.fp16x2_GFLOPS, bw * I), fp32: Math.min(ceilings.fp32_GFLOPS, bw * I) }
})
const roofCfg = {
  fp16: { label: 'Trần fp16 (half2)', color: 'var(--chart-1)' },
  fp32: { label: 'Trần fp32', color: 'var(--chart-2)' },
} satisfies ChartConfig

function Roofline() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Roofline đo được của GTX 1650</CardTitle>
        <CardDescription>
          Đo bằng microbenchmark tự viết. Bên trái điểm gãy, tốc độ bị giới hạn bởi băng thông ({fmt(bw, 1)} GB/s).
          Decode batch nhỏ nằm sâu trong vùng đó, nên tối ưu là đọc trọng số nhanh nhất có thể.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={roofCfg} className="h-72 w-full">
          <LineChart data={roof} margin={{ left: 8, right: 16 }}>
            <CartesianGrid />
            <XAxis
              dataKey="I"
              type="number"
              scale="log"
              domain={[0.25, 1024]}
              ticks={[0.25, 1, 4, 16, 64, 256, 1024]}
              tickFormatter={(v) => `${v}`}
              label={{ value: 'FLOP / byte', position: 'insideBottom', offset: -2 }}
            />
            <YAxis type="number" scale="log" domain={[30, 10000]} ticks={[50, 100, 500, 1000, 5000]} width={50} />
            <ChartTooltip
              content={
                <ChartTooltipContent labelFormatter={(_, p) => `${fmt(p?.[0]?.payload?.I ?? 0, 2)} FLOP/byte`} />
              }
            />
            <ChartLegend content={<ChartLegendContent />} />
            <Line dataKey="fp16" stroke="var(--color-fp16)" dot={false} strokeWidth={2} isAnimationActive={false} />
            <Line dataKey="fp32" stroke="var(--color-fp32)" dot={false} strokeWidth={2} isAnimationActive={false} />
            {decodeIntensity.map((d) => (
              <ReferenceDot
                key={d.batch}
                x={d.intensity}
                y={Math.min(ceilings.fp16x2_GFLOPS, bw * d.intensity)}
                r={5}
                fill="var(--chart-4)"
                stroke="none"
                label={{ value: `decode B=${d.batch}`, position: 'left', fontSize: 11 }}
              />
            ))}
          </LineChart>
        </ChartContainer>
      </CardContent>
      <CardFooter className="flex flex-wrap gap-2">
        <Badge variant="secondary">fp32 {fmt(ceilings.fp32_GFLOPS)} GFLOP/s</Badge>
        <Badge variant="secondary">fp16 {fmt(ceilings.fp16x2_GFLOPS)} GFLOP/s</Badge>
        <Badge variant="secondary">L2 {fmt(ceilings.l2_GBps)} GB/s</Badge>
        <Badge variant="secondary">
          Độ trễ L1/L2/DRAM {ceilings.latency_cycles.L1}/{fmt(ceilings.latency_cycles.L2)}/
          {fmt(ceilings.latency_cycles.DRAM)} chu kỳ
        </Badge>
      </CardFooter>
    </Card>
  )
}

// ---------- Decode theo batch ----------
const decCfg = { tokS: { label: 'tok/s', color: 'var(--chart-1)' } } satisfies ChartConfig

function DecodeByBatch() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Decode theo kích thước batch</CardTitle>
        <CardDescription>
          Batch 1 đạt {decodeByBatch[0].mbu}% trần băng thông. Gộp 8 chuỗi gần như không tốn thêm thời gian đọc trọng
          số, nên tok/s tăng mạnh. Đó là lý do có continuous batching.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={decCfg} className="h-56 w-full">
          <BarChart data={decodeByBatch}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="batch" tickLine={false} axisLine={false} />
            <YAxis width={40} tickLine={false} axisLine={false} />
            <ChartTooltip content={<ChartTooltipContent />} />
            <Bar dataKey="tokS" fill="var(--color-tokS)" radius={4} isAnimationActive={false}>
              <LabelList dataKey="stepMs" position="top" formatter={(v) => `${v} ms/bước`} fontSize={11} />
            </Bar>
          </BarChart>
        </ChartContainer>
      </CardContent>
      <CardFooter className="text-sm text-muted-foreground">
        Tuần tự {fmt(batching.sequential)} tok/s → continuous batching {fmt(batching.continuous)} tok/s (gấp{' '}
        {fmt(batching.continuous / batching.sequential, 2)} lần).
      </CardFooter>
    </Card>
  )
}

// ---------- So sánh engine ----------
const cmpCfg = { tokS: { label: 'tok/s', color: 'var(--chart-2)' } } satisfies ChartConfig

function Compare() {
  const rows = atRate(4)
  return (
    <Card className="lg:col-span-2">
      <CardHeader>
        <CardTitle>So với llama.cpp, Ollama, vLLM ở tải 4 request/s</CardTitle>
        <CardDescription>
          Cùng model Qwen2.5-0.5B fp16, cùng bộ tải open-loop Poisson, cùng GPU. Mỗi engine đo cả cấu hình mặc định và
          cấu hình đã chỉnh.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-6 lg:grid-cols-2">
        <ChartContainer config={cmpCfg} className="h-64 w-full">
          <BarChart data={rows} layout="vertical" margin={{ left: 24, right: 40 }}>
            <CartesianGrid horizontal={false} />
            <XAxis type="number" hide />
            <YAxis type="category" dataKey="name" width={130} tickLine={false} axisLine={false} />
            <ChartTooltip content={<ChartTooltipContent />} />
            <Bar dataKey="tokS" radius={4} isAnimationActive={false}>
              {rows.map((r) => (
                <Cell key={r.key} fill={r.key === 'ours' ? 'var(--chart-1)' : 'var(--chart-3)'} />
              ))}
              <LabelList dataKey="tokS" position="right" formatter={(v) => fmt(Number(v))} fontSize={12} />
            </Bar>
          </BarChart>
        </ChartContainer>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Engine</TableHead>
              <TableHead className="text-right">tok/s</TableHead>
              <TableHead className="text-right">Chờ token đầu p99</TableHead>
              <TableHead className="text-right">VRAM</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={r.key} className={r.key === 'ours' ? 'font-semibold' : ''}>
                <TableCell>{r.name}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.tokS)}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.ttftP99, 2)} s</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.vram)} MiB</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
      <CardFooter className="text-sm text-muted-foreground">
        Chỗ thua được ghi rõ: engine này tốn VRAM nhiều nhất, chỉ chạy Qwen2, chưa có prefill lượng tử hoá. Lệnh tái
        tạo: docs/PERF.md.
      </CardFooter>
    </Card>
  )
}

// ---------- Soak 8 giờ ----------
const soakCfg = {
  vram: { label: 'VRAM (MiB)', color: 'var(--chart-1)' },
  rss: { label: 'RAM tiến trình (MiB)', color: 'var(--chart-2)' },
} satisfies ChartConfig
const thermCfg = { tokS: { label: 'tok/s', color: 'var(--chart-5)' } } satisfies ChartConfig

function Soak() {
  return (
    <Card className="lg:col-span-2">
      <CardHeader>
        <CardTitle>Chạy liên tục {fmt(soak.hours, 1)} giờ</CardTitle>
        <CardDescription>
          Tải đều 1 request/s qua HTTP, ghi mẫu mỗi phút. Bộ nhớ phải phẳng, không được sập.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <StatCard label="Request thành công" value={fmt(soak.requests.ok)} />
          <StatCard label="Lỗi / sập" value={`${soak.requests.err} / 0`} />
          <StatCard label="VRAM" value={`${fmt(soak.vram_mib.min)}–${fmt(soak.vram_mib.max)} MiB`} />
          <StatCard label="Nhiệt độ" value={`${soak.temp_c.min}–${soak.temp_c.max} °C`} />
        </div>
        <div className="grid gap-6 lg:grid-cols-2">
          <ChartContainer config={soakCfg} className="h-56 w-full">
            <LineChart data={soakRows}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="h" type="number" unit="h" tickLine={false} axisLine={false} />
              <YAxis width={45} tickLine={false} axisLine={false} />
              <ChartTooltip content={<ChartTooltipContent />} />
              <ChartLegend content={<ChartLegendContent />} />
              <Line dataKey="vram" stroke="var(--color-vram)" dot={false} isAnimationActive={false} />
              <Line dataKey="rss" stroke="var(--color-rss)" dot={false} isAnimationActive={false} />
            </LineChart>
          </ChartContainer>
          <div>
            <p className="mb-2 text-sm text-muted-foreground">Tốc độ khi GPU nóng dần (batch 16, 12 phút)</p>
            <ChartContainer config={thermCfg} className="h-48 w-full">
              <LineChart data={thermalRows}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="tempC"
                  type="number"
                  unit="°C"
                  domain={['dataMin', 'dataMax']}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis width={40} domain={[0, 'auto']} tickLine={false} axisLine={false} />
                <ChartTooltip content={<ChartTooltipContent />} />
                <Line dataKey="tokS" stroke="var(--color-tokS)" dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartContainer>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

export function Benchmarks() {
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Roofline />
      <DecodeByBatch />
      <Compare />
      <Soak />
    </div>
  )
}
