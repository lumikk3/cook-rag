import { useCallback, useState } from 'react'
import { decideTaste, streamChat, streamVision } from '../api'
import { obs, INTENT_LABEL } from '../obs/store'
import type { AuditLevel } from '../obs/store'
import { sessions, useSessionMessages, nextMessageId } from '../sessions/store'
import type { ChatMessage } from '../sessions/store'
import { runtime, useRunningIds, MAX_CONCURRENT } from '../sessions/runtime'
import { getUserId } from '../lib/user'
import type { ClarifyOption, ErrorBody, UnbanItem } from '../types'

export type { ChatMessage } from '../sessions/store'

const STAGE_LABEL: Record<string, string> = {
  classifying: '正在理解你的问题…',
  recipe_detail: '正在检索菜谱…',
  recommend: '正在挑选合适的菜…',
  meal_plan: '正在编排菜单…',
  preference: '正在记录偏好…',
  chitchat: '正在回应…',
  out_of_scope: '正在判断范围…',
}

function auditFromError(error: ErrorBody): { level: AuditLevel; kind: string; message: string } {
  switch (error.code) {
    case 'E_INJECTION':
      return { level: 'warn', kind: 'guard', message: '安全守卫拦截：输入包含注入指令' }
    case 'E_INPUT_TOO_LONG':
      return { level: 'warn', kind: 'guard', message: '安全守卫拦截：输入超过长度上限' }
    case 'E_RATE_LIMIT':
      return { level: 'warn', kind: 'guard', message: '请求过于频繁，已被限流' }
    default:
      return { level: 'error', kind: 'error', message: error.message }
  }
}

export function useChat(sessionId: string) {
  const messages = useSessionMessages(sessionId)
  const runningIds = useRunningIds()
  const running = runningIds.includes(sessionId)
  // 叫停后又提到够多次：服务端会在对话流里推一张「要解除吗」的卡
  const [unban, setUnban] = useState<UnbanItem[]>([])

  const patch = useCallback(
    (msgId: string, fn: (m: ChatMessage) => ChatMessage) => {
      sessions.patchMessage(sessionId, msgId, fn)
    },
    [sessionId],
  )

  const send = useCallback(
    async (raw: string) => {
      const text = raw.trim()
      if (!text) return
      if (runtime.isRunning(sessionId)) return // 同一会话只允许一条流

      const userMsg: ChatMessage = {
        id: nextMessageId(),
        role: 'user',
        text,
        citations: [],
        error: null,
        degraded: false,
        pending: false,
        stage: '',
        clarify: null,
        hint: null,
      }
      if (runtime.count() >= MAX_CONCURRENT) {
        const busy: ChatMessage = {
          id: nextMessageId(),
          role: 'assistant',
          text: '',
          citations: [],
          error: {
            code: 'E_BUSY',
            message: `当前已有 ${MAX_CONCURRENT} 个会话正在生成，请等其中一个完成再发`,
            retryable: true,
          },
          degraded: false,
          pending: false,
          stage: '',
        }
        sessions.pushMessages(sessionId, [userMsg, busy])
        obs.audit({
          level: 'warn',
          kind: 'busy',
          message: `并发已达上限（${MAX_CONCURRENT}），拒绝新请求`,
          traceId: '',
          sessionId,
          detail: { query: text },
        })
        return
      }

      const botMsg: ChatMessage = {
        id: nextMessageId(),
        role: 'assistant',
        text: '',
        citations: [],
        error: null,
        degraded: false,
        pending: true,
        stage: STAGE_LABEL.classifying,
        clarify: null,
        hint: null,
      }

      if (sessions.messagesOf(sessionId).length === 0) {
        const title = text.length > 24 ? `${text.slice(0, 24)}…` : text
        sessions.setTitle(sessionId, title)
      }
      sessions.pushMessages(sessionId, [userMsg, botMsg])

      const ac = runtime.start(sessionId)

      const traceId = obs.startTrace(sessionId, text)
      obs.audit({
        level: 'info',
        kind: 'request',
        message: `收到提问：${text}`,
        traceId,
        sessionId,
        detail: { query: text },
      })

      try {
        await streamChat({
          message: text,
          sessionId,
          userId: getUserId(),
          signal: ac.signal,
          handlers: {
            onEvent: (raw) => {
              if (raw.event === 'error') return // error 事件统一由 onError 记录，避免重复
              obs.recordEvent(traceId, raw.event, raw.data, raw.trace_id, raw.ts_ms)
              if (raw.event === 'unban') {
                const d = raw.data as { items?: UnbanItem[] }
                if (d?.items?.length) {
                  const incoming = d.items
                  setUnban((prev) => {
                    const seen = new Set(prev.map((x) => x.id))
                    return [...prev, ...incoming.filter((x) => !seen.has(x.id))]
                  })
                }
              }
              if (raw.event === 'intent') {
                const d = raw.data as { type?: string; confidence?: number }
                if (d?.type) {
                  obs.audit({
                    level: 'info',
                    kind: 'intent',
                    message: `识别意图：${INTENT_LABEL[d.type] ?? d.type}${
                      typeof d.confidence === 'number' ? `（置信度 ${d.confidence}）` : ''
                    }`,
                    traceId,
                    sessionId,
                    detail: d,
                  })
                }
              }
            },
            onIntent: (type) => {
              patch(botMsg.id, (m) => ({
                ...m,
                stage: type ? (STAGE_LABEL[type] ?? '正在处理…') : m.stage,
              }))
            },
            onCitations: (citations, source) =>
              patch(botMsg.id, (m) => ({ ...m, citations, source })),
            onClarify: (question, options: ClarifyOption[]) => {
              patch(botMsg.id, (m) => ({ ...m, clarify: { question, options }, pending: false, stage: '' }))
              obs.audit({
                level: 'info',
                kind: 'clarify',
                message: `引导式追问：${question}`,
                traceId,
                sessionId,
                detail: { options: options.map((o) => o.label) },
              })
            },
            onHint: (dish, text) => {
              patch(botMsg.id, (m) => ({ ...m, hint: { dish, text } }))
            },
            onSource: (source, note, count, phase) => {
              if (phase === 'searching') {
                // 本地没命中、正在联网：只改状态提示，别把 source 提前定成 web
                patch(botMsg.id, (m) => ({ ...m, stage: note ?? '本地没找到，正在联网检索…' }))
                obs.audit({
                  level: 'warn',
                  kind: 'source',
                  message: note ?? '本地没找到，正在联网检索…',
                  traceId,
                  sessionId,
                })
                return
              }
              patch(botMsg.id, (m) => ({ ...m, source }))
              obs.audit({
                level: source === 'web' ? 'warn' : 'info',
                kind: 'source',
                message:
                  source === 'web'
                    ? `本地未命中，改走联网检索：${note ?? ''}${typeof count === 'number' ? `（${count} 条）` : ''}`
                    : '答案来自本地菜谱库',
                traceId,
                sessionId,
                detail: typeof count === 'number' ? { count } : null,
              })
            },
            onDelta: (chunk) => patch(botMsg.id, (m) => ({ ...m, text: m.text + chunk })),
            onDone: (degraded, payload) => {
              patch(botMsg.id, (m) => ({
                ...m,
                degraded,
                pending: false,
                stage: '',
                source: payload?.source ?? m.source,
              }))
              obs.finishTrace(traceId, { status: 'ok', degraded })
              obs.audit({
                level: 'info',
                kind: 'answer',
                message: degraded ? '回答完成（降级模式）' : '回答完成',
                traceId,
                sessionId,
                detail: { degraded },
              })
            },
            onError: (error) => {
              patch(botMsg.id, (m) => ({ ...m, error, pending: false, stage: '' }))
              obs.recordEvent(traceId, 'error', error)
              obs.finishTrace(traceId, { status: 'error', error })
              const a = auditFromError(error)
              obs.audit({
                level: a.level,
                kind: a.kind,
                message: a.message,
                traceId,
                sessionId,
                detail: error,
              })
            },
          },
        })
        patch(botMsg.id, (m) => (m.pending ? { ...m, pending: false, stage: '' } : m))
      } catch (e) {
        const aborted = e instanceof DOMException && e.name === 'AbortError'
        patch(botMsg.id, (m) => ({
          ...m,
          pending: false,
          stage: '',
          error: aborted
            ? { code: 'E_ABORTED', message: '已停止生成', retryable: true }
            : { code: 'E_NETWORK', message: '网络异常，请检查后端是否运行', retryable: true },
        }))
        if (aborted) {
          obs.recordEvent(traceId, 'aborted', { reason: '用户中断' })
          obs.finishTrace(traceId, { status: 'aborted' })
          obs.audit({ level: 'warn', kind: 'abort', message: '用户中断生成', traceId, sessionId })
        } else {
          const error: ErrorBody = {
            code: 'E_NETWORK',
            message: '网络异常，请检查后端是否运行',
            retryable: true,
          }
          obs.recordEvent(traceId, 'error', error)
          obs.finishTrace(traceId, { status: 'error', error })
          obs.audit({
            level: 'error',
            kind: 'error',
            message: '网络异常，后端未响应',
            traceId,
            sessionId,
            detail: error,
          })
        }
      } finally {
        runtime.finish(sessionId)
      }
    },
    [patch, sessionId],
  )

  const stop = useCallback(() => {
    runtime.abort(sessionId)
  }, [sessionId])

  /** 解除确认卡上的三个选择：解除并记住 / 只是这次想吃 / 继续叫停 */
  const resolveUnban = useCallback(
    async (id: number, action: 'unban' | 'dismiss_unban' | 'keep_mute') => {
      await decideTaste(id, action)
      setUnban((prev) => prev.filter((u) => u.id !== id))
    },
    [],
  )

  /** 发图：与文字同一条流，只是入口换成 multipart；识别结果挂在用户气泡上 */
  const sendImage = useCallback(
    async (file: File, text: string) => {
      if (runtime.isRunning(sessionId)) return
      if (runtime.count() >= MAX_CONCURRENT) return
      const preview = URL.createObjectURL(file)
      const userMsg: ChatMessage = {
        id: nextMessageId(),
        role: 'user',
        text: text.trim() || '（看图）',
        citations: [],
        error: null,
        degraded: false,
        pending: false,
        stage: '',
        clarify: null,
        hint: null,
        image: { imageId: '', thumbUrl: preview },
      }
      const botMsg: ChatMessage = {
        id: nextMessageId(),
        role: 'assistant',
        text: '',
        citations: [],
        error: null,
        degraded: false,
        pending: true,
        stage: '正在看这张图…',
        clarify: null,
        hint: null,
      }
      if (sessions.messagesOf(sessionId).length === 0) {
        sessions.setTitle(sessionId, '看图做菜')
      }
      sessions.pushMessages(sessionId, [userMsg, botMsg])
      const ac = runtime.start(sessionId)
      const traceId = obs.startTrace(sessionId, '[图片]')
      try {
        await streamVision({
          file,
          text: text.trim(),
          sessionId,
          userId: getUserId(),
          signal: ac.signal,
          handlers: {
            onEvent: (raw) => {
              if (raw.event === 'error') return
              obs.recordEvent(traceId, raw.event, raw.data, raw.trace_id, raw.ts_ms)
            },
            onImage: (payload) => {
              // 服务端已回可持久化的缩略图地址，先释放本地 blob，避免内存泄漏和
              // 把 blob: 地址写进会话存档（刷新后必然变成破图）
              if (payload.thumb_url && preview.startsWith('blob:')) {
                URL.revokeObjectURL(preview)
              }
              patch(userMsg.id, (m) => ({
                ...m,
                image: {
                  imageId: payload.image_id,
                  thumbUrl: payload.thumb_url || m.image?.thumbUrl || '',
                  hint: payload.hint,
                  tier: (payload.vision as { tier?: string } | undefined)?.tier,
                  confidence: (payload.vision as { confidence?: number } | undefined)?.confidence,
                },
              }))
              obs.audit({
                level: 'info',
                kind: 'vision',
                message: `图片识别：${payload.hint ?? ''}`,
                traceId,
                sessionId,
                detail: payload.vision,
              })
            },
            onIntent: (type) => {
              patch(botMsg.id, (m) => ({
                ...m,
                stage: type ? (STAGE_LABEL[type] ?? '正在处理…') : m.stage,
              }))
            },
            onCitations: (citations, source) =>
              patch(botMsg.id, (m) => ({ ...m, citations, source })),
            onClarify: (question, options: ClarifyOption[]) => {
              patch(botMsg.id, (m) => ({ ...m, clarify: { question, options }, pending: false, stage: '' }))
            },
            onHint: (dish, hintText) => {
              patch(botMsg.id, (m) => ({ ...m, hint: { dish, text: hintText } }))
            },
            onSource: (source) => patch(botMsg.id, (m) => ({ ...m, source })),
            onDelta: (chunk) => patch(botMsg.id, (m) => ({ ...m, text: m.text + chunk })),
            onDone: (degraded, payload) => {
              patch(botMsg.id, (m) => ({
                ...m,
                degraded,
                pending: false,
                stage: '',
                source: payload?.source ?? m.source,
              }))
              obs.finishTrace(traceId, { status: 'ok', degraded })
            },
            onError: (error) => {
              if (preview.startsWith('blob:')) URL.revokeObjectURL(preview)
              patch(userMsg.id, (m) => ({
                ...m,
                image: m.image?.thumbUrl.startsWith('blob:')
                  ? { ...m.image, thumbUrl: '' }
                  : m.image ?? null,
              }))
              patch(botMsg.id, (m) => ({ ...m, error, pending: false, stage: '' }))
              obs.recordEvent(traceId, 'error', error)
              obs.finishTrace(traceId, { status: 'error', error })
            },
          },
        })
        patch(botMsg.id, (m) => (m.pending ? { ...m, pending: false, stage: '' } : m))
      } catch (e) {
        if (preview.startsWith('blob:')) URL.revokeObjectURL(preview)
        patch(userMsg.id, (m) => ({
          ...m,
          image: m.image?.thumbUrl.startsWith('blob:')
            ? { ...m.image, thumbUrl: '' }
            : m.image ?? null,
        }))
        const aborted = e instanceof DOMException && e.name === 'AbortError'
        patch(botMsg.id, (m) => ({
          ...m,
          pending: false,
          stage: '',
          error: aborted
            ? { code: 'E_ABORTED', message: '已停止生成', retryable: true }
            : { code: 'E_NETWORK', message: '网络异常，请检查后端是否运行', retryable: true },
        }))
      } finally {
        runtime.finish(sessionId)
      }
    },
    [patch, sessionId],
  )

  return { messages, running, send, sendImage, stop, unban, resolveUnban }
}
