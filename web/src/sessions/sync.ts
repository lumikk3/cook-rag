// 会话同步：localStorage 仍是「当前视图」，服务端是「账号档案」。
// 登录后 hydrate 一次，此后本地有变化就以 1.2s 防抖推一份快照上去（含消息全文）。
import {
  deleteServerSession,
  getServerSession,
  listServerSessions,
  saveServerSession,
} from '../api'
import { auth } from '../lib/auth'
import { sessions } from './store'
import type { ChatMessage, Session } from './store'

let timer: number | undefined
let unsub: (() => void) | undefined
const pushed = new Map<string, string>()

function signature(s: Session): string {
  return `${s.updatedAt}|${s.title}|${s.messages.length}`
}

function toSession(id: string, title: string, messages: ChatMessage[]): Session {
  const now = Date.now()
  return { id, title, createdAt: now, updatedAt: now, messages }
}

export async function hydrateFromServer(): Promise<void> {
  if (!auth.isLoggedIn()) return
  try {
    const list = await listServerSessions()
    if (!list.length) return
    const remote: Session[] = []
    for (const meta of list.slice(0, 60)) {
      const snap = await getServerSession(meta.id)
      if (!snap) continue
      const messages = (snap.messages as ChatMessage[]) ?? []
      remote.push(toSession(snap.id, snap.title || '新会话', messages))
      pushed.set(snap.id, `${Date.parse(meta.updated_at) || 0}|${snap.title}|${messages.length}`)
    }
    sessions.hydrate(remote)
  } catch {
    /* 拿不到服务端历史就用本地的，不打断使用 */
  }
}

/** 单条推送（删除会话时也用它对齐服务端） */
export async function pushSession(id: string): Promise<void> {
  if (!auth.isLoggedIn()) return
  const s = sessions.list().find((x) => x.id === id)
  if (!s || s.messages.length === 0) return
  const sig = signature(s)
  if (pushed.get(id) === sig) return
  const ok = await saveServerSession(id, s.title, s.messages)
  if (ok) pushed.set(id, sig)
}

export async function removeSessionRemote(id: string): Promise<void> {
  pushed.delete(id)
  if (!auth.isLoggedIn()) return
  await deleteServerSession(id)
}

export function startSessionSync(): void {
  stopSessionSync()
  if (!auth.isLoggedIn()) return
  unsub = sessions.subscribe(() => {
    window.clearTimeout(timer)
    timer = window.setTimeout(() => {
      const list = sessions.list()
      // 只推最近改动的三条，避免一次登录把几十个会话全打一遍
      const recent = [...list].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 3)
      for (const s of recent) void pushSession(s.id)
    }, 1200)
  })
}

export function stopSessionSync(): void {
  window.clearTimeout(timer)
  unsub?.()
  unsub = undefined
}

export function resetPushedCache(): void {
  pushed.clear()
}