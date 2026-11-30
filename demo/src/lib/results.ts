// Số đo thật, đọc thẳng từ results/ của repo lúc build (không gõ tay số nào ở đây).
import compare from '@results/compare_engines.json'
import roofline from '@results/roofline.json'
import soakSummary from '@results/soak/soak-8h.summary.json'
import soakRaw from '@results/soak/soak-8h.jsonl?raw'
import stepTime from '@results/step_time-q4gate.json'
import thermal from '@results/thermal.json'
import throughput from '@results/throughput_q4gate.json'

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]

export const ceilings = roofline.ceilings
export const decodeIntensity = roofline.decode_qwen05b_ctx512

const ENGINE_LABEL: Record<string, string> = {
  ours: 'Mini Inference Engine',
  llamacpp: 'llama.cpp',
  'llamacpp-np16': 'llama.cpp (16 slot)',
  ollama: 'Ollama',
  'ollama-np16': 'Ollama (16 slot)',
  vllm: 'vLLM',
}

type Load = { rate: number; tok_s: number; ttft_p99: number; tpot_p99_ms: number }
type Engine = { vram_mib_after_load: number; loads: Load[] }

export const engines = Object.entries(compare as unknown as Record<string, Engine>)
  .filter(([, v]) => v && Array.isArray(v.loads))
  .map(([k, v]) => ({ key: k, name: ENGINE_LABEL[k] ?? k, vram: v.vram_mib_after_load, loads: v.loads }))

export const atRate = (rate: number) =>
  engines.map((e) => {
    const l = e.loads.find((x) => x.rate === rate)!
    return { key: e.key, name: e.name, vram: e.vram, tokS: l.tok_s, ttftP99: l.ttft_p99, tpotP99: l.tpot_p99_ms }
  })

export const decodeByBatch = stepTime.decode.map((d) => ({
  batch: `B=${d.B}`,
  tokS: d.tok_s,
  mbu: Math.round(d.mbu * 1000) / 10,
  stepMs: median(d.step_ms),
}))

export const batching = {
  sequential: median(throughput.sequential.tokens_per_s),
  continuous: median(throughput.continuous.tokens_per_s),
}

export const thermalRows = thermal.rows.map((r) => ({ t: Math.round(r.t), tokS: r.tok_s, tempC: r.temp_c }))

export const soak = soakSummary
export const soakRows = soakRaw
  .split('\n')
  .filter(Boolean)
  .map((l) => JSON.parse(l))
  .filter((r) => r.elapsed_h !== undefined)
  .map((r) => ({
    h: Math.round(r.elapsed_h * 100) / 100,
    vram: +r.vram_mib,
    rss: Math.round(r.rss_mib),
    tempC: +r.temp_c,
  }))
