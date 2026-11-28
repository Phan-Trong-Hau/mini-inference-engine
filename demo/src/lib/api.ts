import OpenAI from 'openai'

/** Client OpenAI chính thức trỏ vào engine: chính nó là bằng chứng "tương thích OpenAI". */
export const openai = new OpenAI({
  baseURL: `${window.location.origin}/v1`,
  apiKey: 'local-demo',
  dangerouslyAllowBrowser: true,
  maxRetries: 0,
})

export type Stats = {
  model: string
  alive: boolean
  time: number
  waiting: number
  running: number
  kv_used: number
  kv_total: number
  output_tokens: number
  prompt_tokens: number
  preemptions: number
  finished: Record<string, number>
  rejected: Record<string, number>
  steps: { sum: number; count: number }
  load: { users: number; ok: number; rejected: number; failed: number }
  gpu: {
    temperature_celsius: number
    sm_clock_mhz: number
    mem_clock_mhz: number
    power_watts: number
    memory_used_mib: number
    utilization_percent: number
  }
}

export async function fetchStats(): Promise<Stats> {
  const r = await fetch('/v1/demo/stats')
  if (!r.ok) throw new Error(`engine trả ${r.status}`)
  return r.json()
}

/** Đặt số người dùng ảo chạy trong server (server/demo_load.py). 0 = dừng. */
export async function setLoad(users: number): Promise<{ users: number }> {
  const r = await fetch('/v1/demo/load', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ users }),
  })
  if (!r.ok) throw new Error(`engine trả ${r.status}`)
  return r.json()
}
