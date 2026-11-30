import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Play, Square } from 'lucide-react'
import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Slider } from '@/components/ui/slider'
import { setLoad, type Stats } from '@/lib/api'

/** Điều khiển "người dùng ảo". Tải được sinh trong server (trình duyệt chỉ mở ~6 kết nối). */
export function LoadPanel({ stats }: { stats?: Stats }) {
  const [users, setUsers] = useState(16)
  const qc = useQueryClient()
  const mut = useMutation({ mutationFn: setLoad, onSuccess: () => qc.invalidateQueries({ queryKey: ['stats'] }) })
  const active = stats?.load.users ?? 0
  const load = stats?.load

  return (
    <Card>
      <CardHeader>
        <CardTitle>Bơm tải: {active ? `${active} người dùng đang gửi` : `${users} người dùng cùng lúc`}</CardTitle>
        <CardDescription>
          Mỗi người dùng ảo gửi request liên tục qua HTTP. Engine gộp tất cả vào chung một lượt tính (continuous
          batching), nên tổng tok/s tăng mà mỗi người vẫn nhận token đều.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <Slider
          min={1}
          max={64}
          value={[users]}
          onValueChange={(v) => setUsers(Array.isArray(v) ? v[0] : v)}
          disabled={active > 0}
        />
        <div className="flex flex-wrap items-center gap-3">
          {active > 0 ? (
            <Button variant="destructive" onClick={() => mut.mutate(0)} disabled={mut.isPending}>
              <Square /> Dừng tải
            </Button>
          ) : (
            <Button onClick={() => mut.mutate(users)} disabled={!stats || mut.isPending}>
              <Play /> Bắt đầu
            </Button>
          )}
          {load && (
            <span className="text-sm text-muted-foreground">
              Xong {load.ok} · Bị từ chối 429: {load.rejected} · Lỗi: {load.failed}
            </span>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
