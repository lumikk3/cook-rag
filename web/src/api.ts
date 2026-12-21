import type {
  AdminInfo,
  AuditRow,
  ChatEvent,
  ClarifyOption,
  DishBrief,
  Envelope,
  LibraryDoc,
  LibraryIndex,
  Recipe,
  Readyz,
  SpinResult,
  TasteZone,
} from './types'
import { auth, authHeader } from './lib/auth'

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? ''

const UNAUTHORIZED: Envelope<never> = {
  ok: false,
  data: null,
  error: { code: 'E_AUTH', message: '登录已过期，请重新登录', retryable: false },
  trace_id: '',
  degraded: false,
}

/** 401 统一处理：清掉本地登录态，路由会自己退回登录页 */
function checkAuth(res: Response): boolean {
  if (res.status === 401) {
    auth.clear()
    return false
  }
  return true
}

// 并发请求同时 401 时只续期一次，避免 refresh 风暴
let refreshInFlight: Promise<boolean> | null = null

/** 用 refresh token 换新 access token；失败返回 false（调用方负责登出） */
function refreshSession(): Promise<boolean> {
  if (refreshInFlight) return refreshInFlight
  const { refresh } = auth.snapshot()
  if (!refresh) return Promise.resolve(false)
  refreshInFlight = (async () => {
    try {
      const res = await fetch(`${BASE}/v1/auth/refresh`, {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: refresh }),
      })
      if (!res.ok) return false
      const env = (await res.json()) as Envelope<AuthPayload>
      if (!env.ok || !env.data) return false
      const { token, refresh_token, user } = env.data
      auth.setSession(token, refresh_token, {
        uid: user.uid,
        username: user.username,
        display_name: user.display_name,
        created_at: user.created_at ?? undefined,
      })
      return true
    } catch {
      return false
    } finally {
      refreshInFlight = null
    }
  })()
  return refreshInFlight
}

/** 带登录态请求：401 时自动续期并重放一次，仍失败才清登录态 */
async function fetchAuth(path: string, init: RequestInit): Promise<Response> {
  const send = (): Promise<Response> =>
    fetch(`${BASE}${path}`, {
      ...init,
      headers: { ...(init.headers as Record<string, string> | undefined), ...authHeader() },
    })
  let res = await send()
  if (res.status === 401) {
    if (await refreshSession()) res = await send()
    if (res.status === 401) auth.clear()
  }
  return res
}

async function getJSON<T>(path: string, signal?: AbortSignal): Promise<Envelope<T>> {
  const res = await fetchAuth(path, { signal, headers: { Accept: 'application/json' } })
  if (!checkAuth(res)) return UNAUTHORIZED as Envelope<T>
  return (await res.json()) as Envelope<T>
}

async function sendJSON<T>(path: string, body: unknown, method = 'POST'): Promise<Envelope<T>> {
  const res = await fetchAuth(path, {
    method,
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: method === 'DELETE' ? undefined : JSON.stringify(body),
  })
  if (!checkAuth(res)) return UNAUTHORIZED as Envelope<T>
  return (await res.json()) as Envelope<T>
}

// ---- 登录 / 注册 ----
export interface AuthPayload {
  token: string
  refresh_token: string
  expires_in: number
  user: { uid: string; username: string; display_name: string; created_at?: string | null }
}

async function postAuth<T>(path: string, body: unknown): Promise<{ ok: boolean; data: T | null; message?: string }> {
  try {
    const env = await sendJSON<T>(path, body)
    return { ok: env.ok && !!env.data, data: env.data, message: env.error?.message }
  } catch {
    return { ok: false, data: null, message: '网络异常，请检查后端是否运行' }
  }
}

export function apiRegister(username: string, password: string, displayName: string) {
  return postAuth<AuthPayload>('/v1/auth/register', {
    username,
    password,
    display_name: displayName,
  })
}

export function apiLogin(username: string, password: string) {
  return postAuth<AuthPayload>('/v1/auth/login', { username, password })
}

export async function apiMe(): Promise<AuthPayload['user'] | null> {
  const env = await getJSON<AuthPayload['user']>('/v1/auth/me')
  return env.ok ? env.data : null
}

export async function apiClaimAnon(anonId: string): Promise<void> {
  try {
    await sendJSON('/v1/auth/claim-anon', { anon_id: anonId })
  } catch {
    /* 认领失败不阻塞登录 */
  }
}

// ---- 服务端会话存档（多租户隔离）----
export interface ServerSession {
  id: string
  title: string
  updated_at: string
  message_count: number
}

export async function listServerSessions(): Promise<ServerSession[]> {
  const env = await getJSON<{ items: ServerSession[] }>('/v1/sessions')
  return env.ok && env.data ? env.data.items : []
}

export async function getServerSession(sid: string): Promise<{ id: string; title: string; messages: unknown[] } | null> {
  const env = await getJSON<{ id: string; title: string; messages: unknown[] }>(`/v1/sessions/${sid}`)
  return env.ok ? env.data : null
}

export async function saveServerSession(sid: string, title: string, messages: unknown[]): Promise<boolean> {
  try {
    const env = await sendJSON(`/v1/sessions/${sid}`, { title, messages }, 'PUT')
    return env.ok
  } catch {
    return false
  }
}

export async function deleteServerSession(sid: string): Promise<void> {
  try {
    await sendJSON(`/v1/sessions/${sid}`, null, 'DELETE')
  } catch {
    /* ignore */
  }
}

// ---- 口味画像（我说了才算 / 猜猜是什么）----
export async function getTasteZones(): Promise<TasteZone | null> {
  const env = await getJSON<TasteZone>('/v1/profile?view=all')
  return env.ok ? env.data : null
}

export async function addManualTaste(kind: string, value: string): Promise<TasteZone | null> {
  try {
    await sendJSON('/v1/profile', { items: [{ kind, value }], source: 'manual' })
  } catch {
    /* 调用方重新拉取 */
  }
  return getTasteZones()
}

export async function decideTaste(
  itemId: number,
  action: 'accept' | 'reject' | 'mute' | 'revive' | 'unban' | 'dismiss_unban' | 'keep_mute',
): Promise<TasteZone | null> {
  try {
    await sendJSON('/v1/profile/decide', { item_id: itemId, action })
  } catch {
    /* ignore */
  }
  return getTasteZones()
}

export async function consolidateTaste(): Promise<{ ok: boolean; created: number; skipped?: string; zone: TasteZone | null }> {
  let created = 0
  let skipped: string | undefined
  try {
    const env = await sendJSON<{ created: number; skipped?: string }>('/v1/profile/consolidate', null)
    created = env.data?.created ?? 0
    skipped = env.data?.skipped
  } catch {
    skipped = '网络异常'
  }
  return { ok: true, created, skipped, zone: await getTasteZones() }
}

export async function deleteTasteItem(itemId: number): Promise<TasteZone | null> {
  try {
    await sendJSON(`/v1/profile/item/${itemId}`, null, 'DELETE')
  } catch {
    /* ignore */
  }
  return getTasteZones()
}

export async function forgetTaste(view: 'all' | 'manual' | 'inferred'): Promise<TasteZone | null> {
  try {
    await sendJSON(`/v1/profile/forget?view=${view}`, null)
  } catch {
    /* ignore */
  }
  return getTasteZones()
}

// ---- 今天吃什么 ----
export interface SpinQuestion {
  id: string
  title: string
  hint: string
  options: { value: string; label: string; emoji: string; desc: string }[]
}

export async function getSpinQuestions(): Promise<SpinQuestion[]> {
  const env = await getJSON<{ questions: SpinQuestion[] }>('/v1/meal-spin/questions')
  return env.ok && env.data ? env.data.questions : []
}

export async function spinMeal(
  answers: Record<string, string>,
  excludeIds: string[] = [],
  sessionId = '',
): Promise<SpinResult | null> {
  const env = await sendJSON<SpinResult>('/v1/meal-spin/spin', {
    answers,
    session_id: sessionId,
    exclude_ids: excludeIds,
  })
  return env.ok ? env.data : null
}

// ---- 审计日志 ----
export async function getAudit(limit = 120): Promise<AuditRow[]> {
  const env = await getJSON<{ items: AuditRow[] }>(`/v1/audit?limit=${limit}`)
  return env.ok && env.data ? env.data.items : []
}

export async function getAuditStats(): Promise<{ total: number; by_action: Record<string, number>; by_result: Record<string, number> } | null> {
  const env = await getJSON<{ total: number; by_action: Record<string, number>; by_result: Record<string, number> }>('/v1/audit/stats')
  return env.ok ? env.data : null
}

export async function adminInfo(): Promise<AdminInfo | null> {
  try {
    const env = await getJSON<AdminInfo>('/v1/admin/info')
    return env.ok ? env.data : null
  } catch {
    return null
  }
}

export async function readyz(): Promise<Readyz | null> {
  try {
    const env = await getJSON<Readyz>('/v1/admin/readyz')
    return env.data
  } catch {
    return null
  }
}

export async function searchDishes(name: string, signal?: AbortSignal): Promise<DishBrief[]> {
  const q = name.trim()
  const env = await getJSON<{ count: number; items: DishBrief[] }>(
    `/v1/dishes?name=${encodeURIComponent(q)}`,
    signal,
  )
  return env.ok && env.data ? env.data.items : []
}

export async function completeDishes(q: string, signal?: AbortSignal): Promise<string[]> {
  const env = await getJSON<{ query: string; items: string[] }>(
    `/v1/dishes/complete?q=${encodeURIComponent(q)}`,
    signal,
  )
  return env.ok && env.data ? env.data.items : []
}

export async function getDish(dishId: string, signal?: AbortSignal): Promise<Recipe | null> {
  // dish_id 含斜杠，需逐段编码
  const path = dishId.split('/').map(encodeURIComponent).join('/')
  const env = await getJSON<Recipe>(`/v1/dishes/${path}`, signal)
  return env.ok ? env.data : null
}

// ---- 知识库目录 ----
export async function getLibrary(signal?: AbortSignal): Promise<LibraryIndex | null> {
  try {
    const env = await getJSON<LibraryIndex>('/v1/library', signal)
    return env.ok ? env.data : null
  } catch {
    return null
  }
}

export async function getLibraryDoc(dishId: string, signal?: AbortSignal): Promise<LibraryDoc | null> {
  const path = dishId.split('/').map(encodeURIComponent).join('/')
  try {
    const env = await getJSON<LibraryDoc>(`/v1/library/doc/${path}`, signal)
    return env.ok ? env.data : null
  } catch {
    return null
  }
}

export interface StreamHandlers {
  onIntent?: (type: string | undefined, phase: string | undefined) => void
  onCitations?: (citations: import('./types').Citation[], source?: 'kb' | 'web') => void
  onDelta?: (text: string) => void
  onClarify?: (question: string, options: ClarifyOption[]) => void
  onHint?: (dish: string, text: string) => void
  onSource?: (source: 'kb' | 'web', note?: string, count?: number, phase?: 'searching' | 'done') => void
  onImage?: (payload: { image_id: string; thumb_url: string; hint?: string; vision?: unknown }) => void
  onDone?: (degraded: boolean, payload?: { clarify?: boolean; source?: 'kb' | 'web' }) => void
  onError?: (err: import('./types').ErrorBody) => void
  onEvent?: (ev: { event: string; data: unknown; trace_id?: string; ts_ms?: number }) => void
}

export async function streamChat(opts: {
  message: string
  sessionId: string
  userId?: string
  signal: AbortSignal
  handlers: StreamHandlers
}): Promise<void> {
  const { message, sessionId, userId, signal, handlers } = opts
  const res = await fetchAuth('/v1/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ message, session_id: sessionId, user_id: userId, stream: true }),
    signal,
  })

  await readSSE(res, handlers)
}

/** 图片检索：multipart 上传，返回同一条 SSE 事件流（首帧是 image 事件） */
export async function streamVision(opts: {
  file: File
  text: string
  sessionId: string
  userId?: string
  signal: AbortSignal
  handlers: StreamHandlers
}): Promise<void> {
  const { file, text, sessionId, userId, signal, handlers } = opts
  const form = new FormData()
  form.append('file', file)
  form.append('text', text)
  form.append('session_id', sessionId)
  form.append('user_id', userId ?? 'anon')
  const res = await fetchAuth('/v1/vision/search', {
    method: 'POST',
    headers: { Accept: 'text/event-stream' },
    body: form,
    signal,
  })
  await readSSE(res, handlers)
}

async function readSSE(res: Response, handlers: StreamHandlers): Promise<void> {
  const ctype = res.headers.get('content-type') ?? ''
  if (!res.ok || ctype.includes('application/json')) {
    // 安全守卫等前置失败会返回普通 Envelope（非 SSE）
    const env = (await res.json()) as Envelope<unknown>
    handlers.onError?.(
      env.error ?? { code: `E_HTTP_${res.status}`, message: '请求失败', retryable: false },
    )
    return
  }
  if (!res.body) {
    handlers.onError?.({ code: 'E_NO_BODY', message: '响应为空', retryable: true })
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buf = ''

  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buf += decoder.decode(value, { stream: true })
      let sep: number
      while ((sep = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, sep).trim()
        buf = buf.slice(sep + 2)
        if (!block.startsWith('data:')) continue
        const payload = block.slice(5).trim()
        if (!payload) continue
        let ev: ChatEvent
        try {
          ev = JSON.parse(payload) as ChatEvent
        } catch {
          continue
        }
        handlers.onEvent?.({
          event: ev.event,
          data: ev.data,
          trace_id: (ev as ChatEvent & { trace_id?: string }).trace_id,
          ts_ms: (ev as ChatEvent & { ts_ms?: number }).ts_ms,
        })
        if (ev.event === 'intent') {
          handlers.onIntent?.(ev.data.type, ev.data.phase)
        } else if (ev.event === 'citation') {
          handlers.onCitations?.(ev.data.citations, ev.data.source)
        } else if (ev.event === 'delta') {
          handlers.onDelta?.(ev.data.text)
        } else if (ev.event === 'clarify') {
          handlers.onClarify?.(ev.data.question, ev.data.options)
        } else if (ev.event === 'hint') {
          handlers.onHint?.(ev.data.dish, ev.data.text)
        } else if (ev.event === 'source') {
          handlers.onSource?.(ev.data.source, ev.data.note, ev.data.count, ev.data.phase)
        } else if (ev.event === 'image') {
          handlers.onImage?.(ev.data)
        } else if (ev.event === 'done') {
          handlers.onDone?.(ev.data.degraded, { clarify: ev.data.clarify, source: ev.data.source })
        } else if (ev.event === 'error') {
          handlers.onError?.(ev.data)
        }
      }
    }
  } finally {
    reader.releaseLock()
  }
}
