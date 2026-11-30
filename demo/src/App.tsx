import { useState } from 'react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@/components/ui/sidebar'
import { AppSidebar, type Page } from '@/features/app-sidebar'
import { Benchmarks } from '@/features/benchmarks'
import { ChatPanel } from '@/features/chat-panel'
import { BatchCard, RequestsCard, StepsCard } from '@/features/inside'
import { LiveCharts } from '@/features/live-charts'
import { LiveReport } from '@/features/live-report'
import { LoadPanel } from '@/features/load-panel'
import { useLiveStats } from '@/hooks/use-live-stats'

export default function App() {
  const { stats, history, online } = useLiveStats()
  const [page, setPage] = useState<Page>('live')
  return (
    <SidebarProvider>
      <AppSidebar page={page} onPage={setPage} stats={stats} online={online} />
      <SidebarInset className="min-w-0">
        <div className="relative p-2">
          <SidebarTrigger className="absolute top-2 left-2 z-20 md:hidden" />
          {page === 'live' ? (
            <>
              {!online && (
                <Alert variant="destructive" className="mb-2">
                  <AlertTitle>Không kết nối được engine</AlertTitle>
                  <AlertDescription>
                    Chạy <code>uv run python -m server --port 8000 --demo</code> rồi tải lại trang. Phần số đã ghi ở trang
                    Reports vẫn xem được.
                  </AlertDescription>
                </Alert>
              )}
              <div className="grid gap-2 xl:grid-cols-[minmax(340px,1fr)_minmax(0,3fr)]">
                <div className="xl:sticky xl:top-2 xl:h-[calc(100svh-1rem)]">
                  <ChatPanel model={stats?.model} />
                </div>
                <div className="min-w-0 space-y-2">
                  <div className="grid gap-2 2xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
                    <LoadPanel stats={stats} />
                    <LiveCharts stats={stats} history={history} part="cards" />
                  </div>
                  <div className="grid gap-2 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
                    <BatchCard />
                    <StepsCard />
                  </div>
                  <LiveCharts stats={stats} history={history} part="charts" />
                  <RequestsCard />
                </div>
              </div>
            </>
          ) : (
            <div className="space-y-6">
              <LiveReport stats={stats} history={history} />
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-lg font-semibold">Số đã ghi</h2>
                  <span className="text-sm text-muted-foreground">Kết quả các bài đo chuẩn, đọc từ results/ của repo</span>
                </div>
                <Benchmarks />
              </div>
            </div>
          )}
        </div>
      </SidebarInset>
    </SidebarProvider>
  )
}
