// 登录态：access/refresh token + 当前用户，全部存 localStorage。
// 这里不直接发请求，只负责状态与读写；请求细节在 api.ts。
import { useSyncExternalStore } from 'react'

export interface User {
  uid: string
  username: string
  display_name: string
  created_at?: string
}

export interface AuthState {
  token: string
  refresh: string
  user: User | null
  /** 启动时用 /auth/me 校验过一次没有 */
  checked: boolean
}

const KEY = 'cookrag.auth.v1'

function empty(): AuthState {
  return { token: '', refresh: '', user: null, checked: false }
}

function load(): AuthState {
  try {
    const raw = window.localStorage.getItem(KEY)
    if (!raw) return empty()
    const parsed = JSON.parse(raw) as Partial<AuthState>
    if (typeof parsed.token === 'string' && parsed.user) {
      return {
        token: parsed.token,
        refresh: typeof parsed.refresh === 'string' ? parsed.refresh : '',
        user: parsed.user as User,
        checked: false,
      }
    }
  } catch {
    /* 坏数据当没登录 */
  }
  return empty()
}

let state: AuthState = load()
const listeners = new Set<() => void>()

function emit(next: AuthState): void {
  state = next
  try {
    if (next.token) {
      window.localStorage.setItem(KEY, JSON.stringify({ token: next.token, refresh: next.refresh, user: next.user }))
    } else {
      window.localStorage.removeItem(KEY)
    }
  } catch {
    /* 隐私模式：只保留内存态 */
  }
  listeners.forEach((fn) => fn())
}

export const auth = {
  snapshot(): AuthState {
    return state
  },

  subscribe(fn: () => void): () => void {
    listeners.add(fn)
    return () => {
      listeners.delete(fn)
    }
  },

  setSession(token: string, refresh: string, user: User): void {
    emit({ token, refresh, user, checked: true })
  },

  setUser(user: User): void {
    emit({ ...state, user, checked: true })
  },

  /** 401 之后调用：清空登录态，让路由回到登录页 */
  clear(): void {
    if (!state.token && !state.user) return
    emit(empty())
  },

  isLoggedIn(): boolean {
    return Boolean(state.token && state.user)
  },
}

export function useAuth(): AuthState {
  return useSyncExternalStore(auth.subscribe, auth.snapshot, auth.snapshot)
}

export function authHeader(): Record<string, string> {
  return state.token ? { Authorization: `Bearer ${state.token}` } : {}
}

export function authToken(): string {
  return state.token
}