// 前端可观测性存储：链路 Trace + 审计日志。
// 单例、内存优先、localStorage 持久化，供 TracePage 通过 useSyncExternalStore 订阅。
// 数据来源是「本次会话内真实发生过的前端→后端交互」：SSE 事件、trace_id、安全守卫/错误结果。
import { useSyncExternalStore } from 'react'

export type TraceStatus = 'running' | 'ok' | 'error' | 'aborted'
export type AuditLevel = 'info' | 'warn' | 'error'

export interface ObsEvent {
  seq: number
  ts: number
  /** 后端生成的相对本轮开始的毫秒数；缺失时退回前端收包时间 */
  srvTs?: number
  event: string
  data: unknown
}

export interface TraceError {
  code: string
  message: string
  retryable: boolean
}

export interface Trace {
  /** 前端本地 id（唯一） */
  id: string
  /** 后端 trace_id；拿到后端值前先用本地 id 占位 */
  traceId: string
  sessionId: string
  query: string
  startedAt: number
  finishedAt: number | null
  status: TraceStatus
  degraded: boolean
  error: TraceError | null
  events: ObsEvent[]
}

export interface Audit {
  id: string
  ts: number
  level: AuditLevel
  kind: string
  message: string
  traceId: string
  sessionId: string
  detail: unknown
}

export interface ObsState {
  traces: Trace[]
  audits: Audit[]
}

export const INTENT_LABEL: Record<string, string> = {
  recipe_recommend: '菜谱推荐',
  recipe_detail: '菜谱详情',
  ingredient_substitute: '食材替换',
  portion_calc: '份量换算',
  meal_plan: '配餐',
  knowledge_query: '知识问答',
  preference_update: '偏好记录',
  chitchat: '闲聊',
  out_of_scope: '超出范围',
}

const STORAGE_KEY = 'cookrag.obs.v1'
const MAX_TRACES = 120
const MAX_AUDITS = 500

let seq = 0
const nextId = () => `obs-${Date.now().toString(36)}-${(++seq).toString(36)}`

function load(): ObsState {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return { traces: [], audits: [] }
    const parsed = JSON.parse(raw) as Partial<ObsState>
    return {
      traces: Array.isArray(parsed.traces) ? parsed.traces.slice(0, MAX_TRACES) : [],
      audits: Array.isArray(parsed.audits) ? parsed.audits.slice(0, MAX_AUDITS) : [],
    }
  } catch {
    return { traces: [], audits: [] }
  }
}

function persist(state: ObsState): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // 存储已满 / 隐私模式等场景静默降级：仅保留内存态
  }
}

// delta 逐块下发时每条都会触发一次状态变更，合并落盘避免主线程被序列化拖慢。
let persistTimer: number | undefined
function schedulePersist(next: ObsState): void {
  state = next
  window.clearTimeout(persistTimer)
  persistTimer = window.setTimeout(() => persist(state), 260)
}

if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', () => persist(state))
  window.addEventListener('beforeunload', () => persist(state))
}

let state: ObsState = load()
const listeners = new Set<() => void>()

function emit(next: ObsState): void {
  schedulePersist(next)
  listeners.forEach((fn) => fn())
}

function lastDeltaIndex(events: ObsEvent[]): number {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    if (events[i].event === 'delta') return i
  }
  return -1
}

export const obs = {
  getSnapshot(): ObsState {
    return state
  },

  subscribe(listener: () => void): () => void {
    listeners.add(listener)
    return () => listeners.delete(listener)
  },

  startTrace(sessionId: string, query: string): string {
    const id = nextId()
    const now = Date.now()
    const trace: Trace = {
      id,
      traceId: id,
      sessionId,
      query,
      startedAt: now,
      finishedAt: null,
      status: 'running',
      degraded: false,
      error: null,
      events: [{ seq: ++seq, ts: now, event: 'request_start', data: { query, session_id: sessionId } }],
    }
    emit({ ...state, traces: [trace, ...state.traces].slice(0, MAX_TRACES) })
    return id
  },

  recordEvent(traceId: string, event: string, data: unknown, backendTraceId?: string, srvTs?: number): void {
    const now = Date.now()
    const traces = state.traces.map((t) => {
      if (t.id !== traceId) return t
      const events = t.events.slice()
      if (event === 'delta') {
        // delta 高频：聚合成单条事件，避免每个 token 一条
        const chunk = ((data as { text?: string })?.text ?? '') as string
        const idx = lastDeltaIndex(events)
        if (idx >= 0) {
          const prev = events[idx]
          const prevText = ((prev.data as { text?: string })?.text ?? '') as string
          events[idx] = {
            ...prev,
            ts: now,
            srvTs: prev.srvTs ?? srvTs,
            data: { text: prevText + chunk },
          }
        } else {
          events.push({ seq: ++seq, ts: now, srvTs, event, data: { text: chunk } })
        }
      } else {
        events.push({ seq: ++seq, ts: now, srvTs, event, data })
      }
      const tid = backendTraceId && t.traceId === t.id ? backendTraceId : t.traceId
      return { ...t, traceId: tid, events }
    })
    emit({ ...state, traces })
  },

  finishTrace(traceId: string, patch: { status: TraceStatus; degraded?: boolean; error?: TraceError | null }): void {
    const traces = state.traces.map((t) =>
      t.id === traceId
        ? {
            ...t,
            finishedAt: Date.now(),
            status: patch.status,
            degraded: patch.degraded ?? t.degraded,
            error: patch.error ?? t.error,
          }
        : t,
    )
    emit({ ...state, traces })
  },

  audit(entry: {
    level: AuditLevel
    kind: string
    message: string
    traceId: string
    sessionId: string
    detail?: unknown
  }): void {
    const audit: Audit = {
      id: nextId(),
      ts: Date.now(),
      level: entry.level,
      kind: entry.kind,
      message: entry.message,
      traceId: entry.traceId,
      sessionId: entry.sessionId,
      detail: entry.detail ?? null,
    }
    emit({ ...state, audits: [audit, ...state.audits].slice(0, MAX_AUDITS) })
  },

  clear(): void {
    emit({ traces: [], audits: [] })
  },

  exportJSON(): string {
    return JSON.stringify(state, null, 2)
  },
}

export function useObs(): ObsState {
  return useSyncExternalStore(obs.subscribe, obs.getSnapshot, obs.getSnapshot)
}
