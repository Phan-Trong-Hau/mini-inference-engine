import { Cpu } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Benchmarks } from '@/features/benchmarks'
import { Inside } from '@/features/inside'
import { LiveReport } from '@/features/live-report'
import { ChatPanel } from '@/features/chat-panel'
import { LiveCharts } from '@/features/live-charts'
import { LoadPanel } from '@/features/load-panel'
import { useLiveStats } from '@/hooks/use-live-stats'

export default function App() {
  const { stats, history, online } = useLiveStats()
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Cpu className="size-8 text-primary" />
          <div>
            <h1 className="text-2xl font-semibold">Mini Inference Engine</h1>
            <p className="text-sm text-muted-foreground">
              Inference server LLM tự viết tới tận kernel CUDA · Qwen2.5 trên GTX 1650 4 GB
            </p>
          </div>
        </div>
        <div className="flex gap-2">
          <Badge variant={online ? 'default' : 'destructive'}>{online ? 'Engine đang chạy' : 'Engine chưa chạy'}</Badge>
          {stats && <Badge variant="outline">{stats.model}</Badge>}
        </div>
      </header>

      <Tabs defaultValue="live">
        <TabsList>
          <TabsTrigger value="live">Chạy trực tiếp</TabsTrigger>
          <TabsTrigger value="inside">Bên trong engine</TabsTrigger>
          <TabsTrigger value="bench">Report</TabsTrigger>
        </TabsList>

        <TabsContent value="live" className="space-y-4">
          {!online && (
            <Alert variant="destructive">
              <AlertTitle>Không kết nối được engine</AlertTitle>
              <AlertDescription>
                Chạy <code>uv run python -m server --port 8000</code> rồi tải lại trang. Phần số đã ghi ở tab Report vẫn xem được.
              </AlertDescription>
            </Alert>
          )}
          <div className="grid gap-4 lg:grid-cols-[2fr_3fr]">
            <ChatPanel model={stats?.model} />
            <div className="space-y-4">
              <LoadPanel stats={stats} />
              <LiveCharts stats={stats} history={history} />
            </div>
          </div>
        </TabsContent>
        <TabsContent value="inside">
          <Inside />
        </TabsContent>
        <TabsContent value="bench" className="space-y-8">
          <LiveReport stats={stats} history={history} />
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-semibold">Số đã ghi</h2>
              <span className="text-sm text-muted-foreground">Kết quả các bài đo chuẩn, đọc từ results/ của repo</span>
            </div>
            <Benchmarks />
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}
