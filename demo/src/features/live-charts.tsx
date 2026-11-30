import { Area, AreaChart, CartesianGrid, Line, LineChart, XAxis, YAxis } from 'recharts'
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
import { StatCard } from './stat-card'

const tokCfg = { tokS: { label: 'tok/s', color: 'var(--chart-1)' } } satisfies ChartConfig
const batchCfg = {
  running: { label: 'Đang chạy trong batch', color: 'var(--chart-2)' },
  waiting: { label: 'Đang xếp hàng', color: 'var(--chart-4)' },
} satisfies ChartConfig
const hwCfg = {
  kvPct: { label: 'KV cache dùng (%)', color: 'var(--chart-3)' },
  tempC: { label: 'Nhiệt độ GPU (°C)', color: 'var(--chart-5)' },
} satisfies ChartConfig

function Chart({ title, desc, children }: { title: string; desc: string; children: React.ReactNode }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{desc}</CardDescription>
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  )
}

export function LiveCharts({ stats, history, part }: { stats?: Stats; history: Point[]; part: 'cards' | 'charts' }) {
  const last = history.at(-1)
  const recent = history.slice(-10)
  const avgTok = recent.length ? recent.reduce((a, p) => a + p.tokS, 0) / recent.length : 0
  if (part === 'cards')
    return (
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <StatCard label="Thông lượng (5 s gần nhất)" value={`${avgTok.toFixed(0)} tok/s`} hint="Tổng mọi người dùng" />
        <StatCard
          label="Trong batch / xếp hàng"
          value={`${stats?.running ?? 0} / ${stats?.waiting ?? 0}`}
          hint="Tối đa 32 chuỗi mỗi bước"
        />
        <StatCard
          label="Một bước engine"
          value={last?.stepMs ? `${last.stepMs.toFixed(1)} ms` : '–'}
          hint="Trần băng thông batch 1: 5,27 ms"
        />
        <StatCard
          label="GPU"
          value={stats ? `${stats.gpu.temperature_celsius} °C` : '–'}
          hint={stats ? `${stats.gpu.memory_used_mib} MiB VRAM · ${stats.gpu.sm_clock_mhz} MHz` : undefined}
        />
      </div>
    )
  return (
    <div className="grid gap-2 lg:grid-cols-3">
      <Chart title="Token mỗi giây" desc="Tổng số token engine sinh ra mỗi giây">
        <ChartContainer config={tokCfg} className="h-48 w-full">
          <AreaChart data={history}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="t" tickLine={false} axisLine={false} unit="s" minTickGap={40} />
            <YAxis width={40} tickLine={false} axisLine={false} />
            <ChartTooltip content={<ChartTooltipContent />} />
            <Area
              dataKey="tokS"
              type="monotone"
              stroke="var(--color-tokS)"
              fill="var(--color-tokS)"
              fillOpacity={0.25}
              isAnimationActive={false}
            />
          </AreaChart>
        </ChartContainer>
      </Chart>
      <Chart title="Scheduler" desc="Số chuỗi trong batch và trong hàng đợi">
        <ChartContainer config={batchCfg} className="h-48 w-full">
          <AreaChart data={history}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="t" tickLine={false} axisLine={false} unit="s" minTickGap={40} />
            <YAxis width={30} tickLine={false} axisLine={false} allowDecimals={false} />
            <ChartTooltip content={<ChartTooltipContent />} />
            <ChartLegend content={<ChartLegendContent />} />
            <Area
              dataKey="running"
              stackId="a"
              type="step"
              stroke="var(--color-running)"
              fill="var(--color-running)"
              fillOpacity={0.4}
              isAnimationActive={false}
            />
            <Area
              dataKey="waiting"
              stackId="a"
              type="step"
              stroke="var(--color-waiting)"
              fill="var(--color-waiting)"
              fillOpacity={0.4}
              isAnimationActive={false}
            />
          </AreaChart>
        </ChartContainer>
      </Chart>
      <Chart title="Bộ nhớ và nhiệt" desc="Block KV phân trang đang cấp, nhiệt độ GPU">
        <ChartContainer config={hwCfg} className="h-48 w-full">
          <LineChart data={history}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="t" tickLine={false} axisLine={false} unit="s" minTickGap={40} />
            <YAxis width={30} tickLine={false} axisLine={false} domain={[0, 100]} />
            <ChartTooltip content={<ChartTooltipContent />} />
            <ChartLegend content={<ChartLegendContent />} />
            <Line dataKey="kvPct" stroke="var(--color-kvPct)" dot={false} isAnimationActive={false} />
            <Line dataKey="tempC" stroke="var(--color-tempC)" dot={false} isAnimationActive={false} />
          </LineChart>
        </ChartContainer>
      </Chart>
    </div>
  )
}
