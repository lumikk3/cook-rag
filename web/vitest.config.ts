import { defineConfig } from 'vitest/config'

// 单元测试独立配置：不加载 react 插件（只测纯逻辑模块），不碰 vite.config.ts 的构建行为。
// jsdom 只为 localStorage/window 依赖（auth.ts / user.ts）提供环境。
export default defineConfig({
  test: {
    environment: 'jsdom',
    include: ['tests/**/*.test.ts'],
  },
})