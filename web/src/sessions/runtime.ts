// 会话运行时：把「正在生成 / 停止 / 中断信号」从页面级单例改成会话级注册表，
// 让不同会话各自跑一条 SSE 流、互不阻塞；切换会话不打断后台生成。
import { useSyncExternalStore } from 'react'

/** 前端并发上限：浏览器同域 SSE 长连接有限，且模型侧同时多路会互相拖慢。 */
export const MAX_CONCURRENT = 3

interface Run {
  sessionId: string
  controller: AbortController
  startedAt: number
}

const runs = new Map<string, Run>()
const listeners = new Set<() => void>()
let runningIds: string[] = []

function publish(): void {
  runningIds = Array.from(runs.keys())
  listeners.forEach((fn) => {
    fn()
  })
}

export const runtime = {
  subscribe(listener: () => void): () => void {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },

  /** 稳定引用，供 useSyncExternalStore 使用 */
  getRunningIds(): string[] {
    return runningIds
  },

  isRunning(sessionId: string): boolean {
    return runs.has(sessionId)
  },

  count(): number {
    return runs.size
  },

  /** 登记一次生成，返回该会话专属的中断器（同会话重复调用会先中断旧的） */
  start(sessionId: string): AbortController {
    const prev = runs.get(sessionId)
    if (prev) prev.controller.abort()
    const controller = new AbortController()
    runs.set(sessionId, { sessionId, controller, startedAt: Date.now() })
    publish()
    return controller
  },

  finish(sessionId: string): void {
    if (!runs.delete(sessionId)) return
    publish()
  },

  abort(sessionId: string): void {
    runs.get(sessionId)?.controller.abort()
  },
}

export function useRunningIds(): string[] {
  return useSyncExternalStore(runtime.subscribe, runtime.getRunningIds, runtime.getRunningIds)
}
