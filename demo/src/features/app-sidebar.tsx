import { Activity, ChartColumn, Cpu, PanelLeft, Thermometer } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from '@/components/ui/sidebar'
import type { Stats } from '@/lib/api'

export type Page = 'live' | 'reports'

const PAGES: { id: Page; label: string; icon: typeof Activity }[] = [
  { id: 'live', label: 'Live', icon: Activity },
  { id: 'reports', label: 'Reports', icon: ChartColumn },
]

export function AppSidebar({
  page,
  onPage,
  stats,
  online,
}: {
  page: Page
  onPage: (p: Page) => void
  stats?: Stats
  online: boolean
}) {
  const { toggleSidebar, open } = useSidebar()
  return (
    <Sidebar collapsible="icon">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton size="lg" tooltip="Mini Inference Engine">
              <div className="flex aspect-square size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
                <Cpu className="size-4" />
              </div>
              <div className="grid flex-1 text-left leading-tight">
                <span className="truncate font-semibold">Mini Inference Engine</span>
                <span className="truncate text-xs text-muted-foreground">Qwen2.5 · GTX 1650 4 GB</span>
              </div>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel>Demo</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {PAGES.map((p) => (
                <SidebarMenuItem key={p.id}>
                  <SidebarMenuButton isActive={page === p.id} onClick={() => onPage(p.id)} tooltip={p.label}>
                    <p.icon />
                    <span>{p.label}</span>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton
              tooltip={online ? `Engine online · ${stats?.model ?? ''}` : 'Engine offline'}
              className="h-auto items-start"
            >
              <span className={`mt-1 size-2.5 shrink-0 rounded-full ${online ? 'bg-primary' : 'bg-destructive'}`} />
              <div className="grid min-w-0 gap-1 group-data-[collapsible=icon]:hidden">
                <Badge variant={online ? 'default' : 'destructive'} className="w-fit">
                  {online ? 'Engine online' : 'Engine offline'}
                </Badge>
                {stats && <span className="truncate text-xs text-muted-foreground">{stats.model}</span>}
              </div>
            </SidebarMenuButton>
          </SidebarMenuItem>
          {stats && (
            <SidebarMenuItem>
              <SidebarMenuButton
                tooltip={`${stats.gpu.temperature_celsius} °C · ${stats.gpu.memory_used_mib} MiB`}
                className="text-xs"
              >
                <Thermometer />
                <span>
                  {stats.gpu.temperature_celsius} °C · {stats.gpu.memory_used_mib} MiB VRAM
                </span>
              </SidebarMenuButton>
            </SidebarMenuItem>
          )}
          <SidebarMenuItem>
            <SidebarMenuButton onClick={toggleSidebar} tooltip="Mở rộng (Ctrl+B)">
              <PanelLeft />
              <span>{open ? 'Thu gọn (Ctrl+B)' : 'Mở rộng'}</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  )
}
