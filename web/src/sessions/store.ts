// 会话存储：管理多会话（历史会话）及其消息，localStorage 持久化。
// 会话以「会话编号」标识，标题取首条用户消息，列表按最近活跃排序。
import { useSyncExternalStore } from 'react'
import type { Citation, ClarifyOption, ErrorBody } from '../types'

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  citations: Citation[]
  error: ErrorBody | null
  degraded: boolean
  pending: boolean
  stage: string
  /** 引导式追问（P1）：有值时渲染成可点选的选项 */
  clarify?: { question: string; options: ClarifyOption[] } | null
  hint?: { dish: string; text: string } | null
  /** 这轮答案的资料来源：kb=本地库，web=联网（要显式提示未核实） */
  source?: 'kb' | 'web'
  /** 图片入口：用户发的图与识别结果 */
  image?: {
    imageId: string
    thumbUrl: string
    hint?: string
    tier?: string
    confidence?: number
  } | null
}

export interface Session {
  /** 会话编号（如 web-xxxx） */
  id: string
  title: string
  createdAt: number
  updatedAt: number
  messages: ChatMessage[]
}

export interface SessionsState {
  sessions: Session[]
  currentId: string
}

const STORAGE_KEY = 'cookrag.sessions.v1'
const MAX_SESSIONS = 200
const EMPTY_MESSAGES: ChatMessage[] = []

let seq = 0
export const nextMessageId = () => `m${Date.now().toString(36)}${(++seq).toString(36)}`

export function newSessionId(): string {
  return `web-${Math.random().toString(36).slice(2, 10)}`
}

function makeSession(id?: string): Session {
  const now = Date.now()
  return {
    id: id ?? newSessionId(),
    title: '新会话',
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

function load(): SessionsState {
  let list: Session[] = []
  let currentId = ''
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SessionsState>
      if (Array.isArray(parsed.sessions)) list = parsed.sessions.slice(0, MAX_SESSIONS)
      if (typeof parsed.currentId === 'string') currentId = parsed.currentId
    }
  } catch {
    list = []
  }
  list = list.filter(
    (s) => s && typeof s.id === 'string' && Array.isArray(s.messages),
  )
  if (list.length === 0) {
    const s = makeSession()
    return { sessions: [s], currentId: s.id }
  }
  if (!list.some((s) => s.id === currentId)) currentId = list[0].id
  return { sessions: list, currentId }
}

let state: SessionsState = load()
const listeners = new Set<() => void>()

// 流式期间每条 delta 都会触发一次写入；本地 JSON 序列化很重，
// 因此合并成短延迟批量落盘，并在页面隐藏/卸载时立即冲刷，避免丢数据。
let persistTimer: number | undefined

function persistNow(): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // 存储已满 / 隐私模式静默降级：仅保留内存态
  }
}

function schedulePersist(): void {
  window.clearTimeout(persistTimer)
  persistTimer = window.setTimeout(persistNow, 250)
}

if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', persistNow)
  window.addEventListener('beforeunload', persistNow)
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') persistNow()
  })
}

function emit(next: SessionsState): void {
  state = next
  schedulePersist()
  listeners.forEach((fn) => fn())
}

export const sessions = {
  getSnapshot(): SessionsState {
    return state
  },

  subscribe(listener: () => void): () => void {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },

  list(): Session[] {
    return state.sessions
  },

  current(): Session | null {
    return state.sessions.find((s) => s.id === state.currentId) ?? null
  },

  messagesOf(id: string): ChatMessage[] {
    return state.sessions.find((s) => s.id === id)?.messages ?? EMPTY_MESSAGES
  },

  create(): string {
    const s = makeSession()
    emit({ sessions: [s, ...state.sessions].slice(0, MAX_SESSIONS), currentId: s.id })
    return s.id
  },

  /** 登录后把服务端的历史并进来：同 id 时以「本地有内容」优先，避免覆盖正在进行的对话 */
  hydrate(remote: Session[]): void {
    if (!remote.length) return
    const map = new Map(state.sessions.map((s) => [s.id, s]))
    for (const r of remote) {
      const local = map.get(r.id)
      if (!local) {
        map.set(r.id, r)
        continue
      }
      if (local.messages.length === 0 && r.messages.length) {
        map.set(r.id, { ...r, updatedAt: Math.max(local.updatedAt, r.updatedAt) })
      }
    }
    const sessions = [...map.values()].sort((a, b) => b.updatedAt - a.updatedAt)
    const currentId = sessions.some((s) => s.id === state.currentId) ? state.currentId : sessions[0].id
    emit({ sessions, currentId })
  },

  /** 换账号时清空本地视图，避免上一个账号的会话串到新账号下 */
  reset(): void {
    const s = makeSession()
    emit({ sessions: [s], currentId: s.id })
  },

  select(id: string): void {
    if (state.currentId === id) return
    if (!state.sessions.some((s) => s.id === id)) return
    emit({ ...state, currentId: id })
  },

  setTitle(id: string, title: string): void {
    const sessions = state.sessions.map((s) => (s.id === id ? { ...s, title } : s))
    emit({ ...state, sessions })
  },

  pushMessages(id: string, msgs: ChatMessage[]): void {
    const sessions = state.sessions.map((s) =>
      s.id === id ? { ...s, messages: [...s.messages, ...msgs], updatedAt: Date.now() } : s,
    )
    emit({ ...state, sessions })
  },

  patchMessage(id: string, msgId: string, fn: (m: ChatMessage) => ChatMessage): void {
    const sessions = state.sessions.map((s) => {
      if (s.id !== id) return s
      return { ...s, messages: s.messages.map((m) => (m.id === msgId ? fn(m) : m)), updatedAt: Date.now() }
    })
    emit({ ...state, sessions })
  },

  clearMessages(id: string): void {
    const sessions = state.sessions.map((s) =>
      s.id === id ? { ...s, messages: [], updatedAt: Date.now() } : s,
    )
    emit({ ...state, sessions })
  },

  remove(id: string): void {
    let sessions = state.sessions.filter((s) => s.id !== id)
    let currentId = state.currentId
    if (state.currentId === id) {
      if (sessions.length === 0) {
        const s = makeSession()
        sessions = [s]
        currentId = s.id
      } else {
        currentId = sessions[0].id
      }
    }
    emit({ sessions, currentId })
  },
}

export function useSessions(): SessionsState {
  return useSyncExternalStore(sessions.subscribe, sessions.getSnapshot, sessions.getSnapshot)
}

export function useSessionMessages(id: string): ChatMessage[] {
  return useSyncExternalStore(
    sessions.subscribe,
    () => sessions.messagesOf(id),
    () => EMPTY_MESSAGES,
  )
}
