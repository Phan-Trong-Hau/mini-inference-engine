import { useMutation } from '@tanstack/react-query'
import { ArrowDown, Send, Square } from 'lucide-react'
import { useRef, useState } from 'react'
import { StickToBottom, useStickToBottomContext } from 'use-stick-to-bottom'
import { useLocalStorage } from 'usehooks-ts'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { Textarea } from '@/components/ui/textarea'
import { openai } from '@/lib/api'

type Turn = { role: 'user' | 'assistant'; content: string }
type Timing = { ttftMs: number; tokens: number; tokS: number }

const SAMPLE = 'Giải thích ngắn gọn vì sao sinh văn bản bằng LLM bị giới hạn bởi băng thông bộ nhớ GPU.'

export function ChatPanel({ model }: { model?: string }) {
  const [input, setInput] = useState(SAMPLE)
  // Giữ hội thoại qua lần tải lại trang (localStorage của trình duyệt)
  const [turns, setTurns] = useLocalStorage<Turn[]>('mie-demo-chat', [])
  const [timing, setTiming] = useState<Timing | null>(null)
  const abort = useRef<AbortController | null>(null)

  const send = useMutation({
    mutationFn: async (history: Turn[]) => {
      abort.current = new AbortController()
      const start = performance.now()
      let first = 0
      let n = 0
      const stream = await openai.chat.completions.create(
        { model: model!, messages: history, stream: true, max_tokens: 400, temperature: 0.7 },
        { signal: abort.current.signal },
      )
      for await (const chunk of stream) {
        const piece = chunk.choices[0]?.delta?.content
        if (!piece) continue
        n += 1
        if (!first) first = performance.now()
        setTurns((t) => [...t.slice(0, -1), { role: 'assistant', content: t.at(-1)!.content + piece }])
        const now = performance.now()
        setTiming({ ttftMs: first - start, tokens: n, tokS: n > 1 ? (n - 1) / ((now - first) / 1000) : 0 })
      }
    },
  })

  const submit = () => {
    if (!input.trim() || !model) return
    const history: Turn[] = [...turns, { role: 'user', content: input.trim() }]
    setTurns([...history, { role: 'assistant', content: '' }])
    setInput('')
    setTiming(null)
    send.mutate(history)
  }

  return (
    <Card className="flex h-full flex-col">
      <CardHeader>
        <CardTitle>Chat qua API OpenAI</CardTitle>
        <CardDescription>
          Trang này gọi bằng SDK <code>openai</code> chính thức. Chữ hiện ra đúng lúc engine sinh từng token. Model 0.5B
          rất nhỏ nên nội dung trả lời có thể sai: thứ cần xem ở đây là tốc độ.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex min-h-0 flex-1 flex-col">
        {/* Tự cuộn theo chữ đang chảy; người dùng cuộn lên thì thôi, hiện nút quay xuống */}
        <StickToBottom
          className="relative h-80 rounded-md border xl:h-auto xl:min-h-0 xl:flex-1"
          resize="smooth"
          initial="instant"
        >
          <StickToBottom.Content className="space-y-3 p-3">
            {turns.length === 0 && <p className="text-sm text-muted-foreground">Gửi một câu hỏi để bắt đầu.</p>}
            {turns.map((t, i) => (
              <div key={i} className={t.role === 'user' ? 'text-right' : ''}>
                <div
                  className={
                    'inline-block max-w-[90%] whitespace-pre-wrap rounded-lg px-3 py-2 text-left text-sm ' +
                    (t.role === 'user' ? 'bg-primary text-primary-foreground' : 'bg-muted')
                  }
                >
                  {t.content || '…'}
                </div>
              </div>
            ))}
          </StickToBottom.Content>
          <ScrollToBottom />
        </StickToBottom>
        <div className="mt-3 flex flex-wrap gap-2">
          <Badge variant="outline">Chờ token đầu: {timing ? `${timing.ttftMs.toFixed(0)} ms` : '–'}</Badge>
          <Badge variant="outline">Token: {timing?.tokens ?? 0}</Badge>
          <Badge variant="outline">Tốc độ: {timing ? `${timing.tokS.toFixed(0)} tok/s` : '–'}</Badge>
          {send.isError && <Badge variant="destructive">{String((send.error as Error).message)}</Badge>}
        </div>
      </CardContent>
      <CardFooter className="gap-2">
        <Button variant="ghost" onClick={() => setTurns([])} disabled={send.isPending || turns.length === 0}>
          Xoá
        </Button>
        <Textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          placeholder="Hỏi gì đó…"
          className="min-h-10"
        />
        {send.isPending ? (
          <Button variant="secondary" onClick={() => abort.current?.abort()}>
            <Square /> Dừng
          </Button>
        ) : (
          <Button onClick={submit} disabled={!model}>
            <Send /> Gửi
          </Button>
        )}
      </CardFooter>
    </Card>
  )
}

function ScrollToBottom() {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext()
  if (isAtBottom) return null
  return (
    <Button
      size="icon"
      variant="secondary"
      className="absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full"
      onClick={() => scrollToBottom()}
      aria-label="Cuộn xuống cuối"
    >
      <ArrowDown />
    </Button>
  )
}
