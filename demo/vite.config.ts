import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Bản build được server FastAPI phục vụ ở /demo (server/app.py: _mount_demo).
// Khi dev, /v1 được chuyển tiếp tới server engine ở cổng 8000.
export default defineConfig({
  base: '/demo/',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(import.meta.dirname, './src'),
      '@results': path.resolve(import.meta.dirname, '../results'),
    },
  },
  server: {
    proxy: { '/v1': 'http://127.0.0.1:8000', '/health': 'http://127.0.0.1:8000' },
    fs: { allow: ['..'] },
  },
})
