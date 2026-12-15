import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 相对 base：生产构建后可挂在任意子路径（本项目挂 /app）
export default defineConfig({
  plugins: [react()],
  base: './',
  build: { outDir: 'dist', sourcemap: false },
  server: {
    port: 5173,
    proxy: {
      '/v1': 'http://127.0.0.1:8000',
      '/healthz': 'http://127.0.0.1:8000',
      '/readyz': 'http://127.0.0.1:8000',
    },
  },
})
