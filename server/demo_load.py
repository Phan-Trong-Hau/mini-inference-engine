"""Bộ tạo tải cho UI demo (demo/): N "người dùng ảo" chạy NGAY TRONG server, mỗi người gửi
request chat stream qua HTTP tới chính server này, xong request này thì gửi request kế.

Vì sao không sinh tải từ trình duyệt: trình duyệt chỉ mở ~6 kết nối HTTP/1.1 tới một host, nên
16 người dùng ảo trên trang web chỉ thành 6 request đồng thời. Tải sinh ở đây vẫn đi trọn đường
HTTP → hàng đợi → scheduler như client thật. Chỉ dùng cho demo cục bộ: giới hạn MAX_USERS.
"""

from __future__ import annotations

import asyncio
import random

import httpx

MAX_USERS = 64
PROMPTS = (
    "Kể một câu chuyện ngắn về một con mèo học lập trình.",
    "Liệt kê 10 thành phố lớn ở châu Á và một điểm nổi bật của mỗi nơi.",
    "Viết một hàm Python kiểm tra số nguyên tố và giải thích từng dòng.",
    "So sánh tàu hoả và máy bay cho chuyến đi 800 km.",
    "Tóm tắt lịch sử của Internet trong năm đoạn.",
)


class DemoLoad:
    def __init__(self) -> None:
        self.tasks: list[asyncio.Task] = []
        self.client: httpx.AsyncClient | None = None
        self.counts = {"ok": 0, "rejected": 0, "failed": 0}

    @property
    def users(self) -> int:
        return len(self.tasks)

    async def set_users(self, n: int, base_url: str, model: str) -> None:
        n = max(0, min(MAX_USERS, n))
        await self.stop()
        if n == 0:
            return
        self.counts = {"ok": 0, "rejected": 0, "failed": 0}
        self.client = httpx.AsyncClient(base_url=base_url, timeout=120,
                                        headers={"x-mie-demo": "1"},
                                        limits=httpx.Limits(max_connections=MAX_USERS + 4))
        self.tasks = [asyncio.create_task(self._user(i, model)) for i in range(n)]

    async def stop(self) -> None:
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []
        if self.client:
            await self.client.aclose()
            self.client = None

    async def _user(self, i: int, model: str) -> None:
        rng = random.Random(i)
        assert self.client is not None
        while True:
            body = {"model": model, "stream": True, "temperature": 0.8,
                    "max_tokens": rng.randint(64, 256),
                    "messages": [{"role": "user", "content": rng.choice(PROMPTS)}]}
            try:
                async with self.client.stream("POST", "/v1/chat/completions", json=body) as r:
                    if r.status_code == 429:
                        self.counts["rejected"] += 1
                        await asyncio.sleep(0.5)
                        continue
                    if r.status_code != 200:
                        self.counts["failed"] += 1
                        await asyncio.sleep(0.5)
                        continue
                    async for _ in r.aiter_lines():
                        pass
                self.counts["ok"] += 1
            except httpx.HTTPError:
                self.counts["failed"] += 1
                await asyncio.sleep(0.5)
