import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { fetchStats, type Stats } from '@/lib/api'

export type Point = {
  t: number // giây kể từ lúc mở trang
  tokS: number
  running: number
  waiting: number
  kvPct: number
  stepMs: number
  tempC: number
  vramMib: number
}

const WINDOW = 120 // số điểm giữ lại (≈ 60 s với chu kỳ 500 ms)

/** Hỏi /v1/demo/stats mỗi 500 ms; tính tok/s và ms/bước từ hiệu hai lần đọc liên tiếp. */
export function useLiveStats() {
  const q = useQuery({ queryKey: ['stats'], queryFn: fetchStats, refetchInterval: 500, retry: false })
  const prev = useRef<Stats | null>(null)
  const t0 = useRef<number | null>(null)
  const [history, setHistory] = useState<Point[]>([])

  useEffect(() => {
    const s = q.data
    if (!s) return
    const p = prev.current
    prev.current = s
    if (!p || s.time <= p.time) return
    t0.current ??= p.time
    const dt = s.time - p.time
    const dSteps = s.steps.count - p.steps.count
    const point: Point = {
      t: +(s.time - t0.current).toFixed(1),
      tokS: Math.max(0, (s.output_tokens - p.output_tokens) / dt),
      running: s.running,
      waiting: s.waiting,
      kvPct: s.kv_total ? (100 * s.kv_used) / s.kv_total : 0,
      stepMs: dSteps > 0 ? (1000 * (s.steps.sum - p.steps.sum)) / dSteps : 0,
      tempC: s.gpu.temperature_celsius,
      vramMib: s.gpu.memory_used_mib,
    }
    setHistory((h) => [...h.slice(-WINDOW + 1), point])
  }, [q.data])

  return { stats: q.data, history, error: q.error, online: !!q.data && !q.isError }
}
