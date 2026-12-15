import { useCallback, useEffect, useMemo, useState } from 'react'
import { getAudit, getAuditStats } from '../api'
import type { AuditRow } from '../types'
import './audit.css'

const ACTION_LABEL: Record<string, string> = {
  'auth.register': '注册账号',
  'auth.login': '登录',
  'auth.refresh': '续期令牌',
  'auth.claim_anon': '认领匿名记忆',
  'chat.ask': '提问',
  'chat.ask_with_image': '看图提问',
  'vision.analyze': '图片识别',
  'taste.add_manual': '添加口味',
  'taste.decide': '确认口味',
  'taste.consolidate': '归纳口味',
  'taste.forget': '清空口味',
  'taste.delete_item': '删除口味',
  'session.save': '保存会话',
  'session.delete': '删除会话',
  'session.list': '读取会话列表',
  'session.read': '打开会话',
  'meal.spin': '掷骰子',
  'meal.questions': '读取题库',
  'taste.read': '查看口味',
  'taste.decay': '口味衰减',
  'auth.me': '校验登录态',
  'me.overview': '查看账号概览',
  'audit.read': '查看审计',
  'audit.stats': '审计统计',
  'library.read': '查看菜谱库',
  'trace.read': '查看链路',
}

const RESULT_LABEL: Record<string, string> = { ok: '成功', denied: '被拒绝', error: '失败' }

const METHOD_VERB: Record<string, string> = {
  GET: '查看',
  POST: '提交',
  PUT: '更新',
  PATCH: '更新',
  DELETE: '删除',
}

function decodeSafe(s: string): string {
  try {
    return decodeURIComponent(s)
  } catch {
    return s
  }
}

function baseName(p: string): string {
  const last = decodeSafe(p.split('/').pop() || '')
  return last.replace(/\.(md|jpe?g|png|webp|gif|svg)$/i, '')
}

/** 把 /v1/dishes/meat_dish/柱候牛腩/柱候牛腩.md 这类程序路径翻成「菜谱《柱候牛腩》」。 */
function describeRoute(method: string, rawPath: string): { verb: string; object: string } {
  const [pathPart, queryPart] = rawPath.split('?')
  const qs = new URLSearchParams(queryPart || '')
  const segs = pathPart.split('/').filter(Boolean)
  const rest = segs[0] === 'v1' ? segs.slice(1) : segs
  const verb = METHOD_VERB[method.toUpperCase()] ?? method.toUpperCase()
  const head = rest[0] ?? ''

  let object = ''
  if (head === 'dishes') {
    // dishes/:cat/:dir/:file 或 dishes/:id
    const name = rest[3] ? baseName(rest[3]) : rest[2] ? baseName(rest[2]) : ''
    object = name ? `菜谱《${name}》` : '菜谱库'
  } else if (head === 'library') {
    const p = qs.get('path') || ''
    if (rest[1] === 'image') object = `配图${p ? `《${baseName(p)}》` : ''}`
    else if (rest[1] === 'doc') object = `知识库文档${p ? `《${baseName(p)}》` : ''}`
    else object = '知识库'
  } else if (head === 'vision') {
    object = rest[1] === 'search' ? '拍照识菜' : '视觉服务'
  } else if (head === 'chat') {
    object = '对话提问'
  } else if (head === 'spin') {
    object = '今天吃什么'
  } else if (head === 'sessions') {
    object = rest[1] ? '会话' : '会话列表'
  } else if (head === 'profile') {
    object = '个人画像'
  } else if (head === 'taste') {
    object = '口味偏好'
  } else if (head === 'auth') {
    object = '账号认证'
  } else if (head === 'audit') {
    object = '审计日志'
  } else if (head === 'admin') {
    object = '管理后台'
  } else if (head === 'health' || head === 'readyz') {
    object = '健康检查'
  } else if (head === 'me') {
    object = '账号概览'
  } else if (head === 'web') {
    object = '联网检索'
  } else {
    // 认不出的路由：去掉 /v1 前缀和 query，至少不展示成一长串原始 URL
    object = decodeSafe(pathPart).replace(/^\/v1\/?/, '/').slice(0, 48)
  }
  return { verb, object }
}

function actionLabel(action: string): string {
  if (ACTION_LABEL[action]) return ACTION_LABEL[action]
  const m = /^(get|post|put|patch|delete)\s+(\S+)$/i.exec(action)
  if (m) {
    const { verb, object } = describeRoute(m[1], m[2])
    return `${verb}${object}`
  }
  return action
}

/** 对象列：可能是完整 URL、纯路径或带 query 的资源地址。 */
function targetLabel(target: string): string {
  if (!target) return '—'
  let path = target
  try {
    if (/^https?:\/\//i.test(target)) path = new URL(target).pathname + (new URL(target).search || '')
  } catch {
    /* 非法 URL 就按原字符串处理 */
  }
  const m = /^(get|post|put|patch|delete)\s+(\S+)$/i.exec(path)
  if (m) path = m[2]
  const { object } = describeRoute('GET', path)
  return object
}

function timeOf(ts: string): string {
  const d = new Date(ts)
  if (Number.isNaN(d.getTime())) return ts
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
}

export function AuditPanel() {
  const [rows, setRows] = useState<AuditRow[]>([])
  const [stats, setStats] = useState<{ total: number; by_action: Record<string, number>; by_result: Record<string, number> } | null>(null)
  const [loading, setLoading] = useState(true)
  const [result, setResult] = useState<'' | 'ok' | 'denied' | 'error'>('')
  const [action, setAction] = useState('')
  const [q, setQ] = useState('')
  const [openId, setOpenId] = useState<number | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [list, s] = await Promise.all([
        getAudit(200),
        getAuditStats(),
      ])
      setRows(list)
      setStats(s)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const actions = useMemo(() => {
    const seen = new Map<string, number>()
    for (const r of rows) seen.set(r.action, (seen.get(r.action) ?? 0) + 1)
    return [...seen.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8)
  }, [rows])

  const shown = useMemo(() => {
    const kw = q.trim().toLowerCase()
    return rows.filter((r) => {
      if (result && r.result !== result) return false
      if (action && r.action !== action) return false
      if (!kw) return true
      return (
        r.trace_id.toLowerCase().includes(kw) ||
        r.target.toLowerCase().includes(kw) ||
        r.action.toLowerCase().includes(kw) ||
        JSON.stringify(r.detail || {}).toLowerCase().includes(kw)
      )
    })
  }, [rows, result, action, q])

  const counts = stats?.by_result ?? {}
  const okN = counts.ok ?? 0
  const deniedN = counts.denied ?? 0
  const errN = counts.error ?? 0

  return (
    <section className="audit-panel">
      <div className="audit-note">
        <b>这是服务端审计日志</b>
        <span>
          只追加、不可改：数据库层装了 BEFORE UPDATE/DELETE 触发器，谁想改历史都会直接报错。
          每条记录的是「谁 · 什么时候 · 对什么 · 做了什么 · 结果」，正文不入库，只留长度与筛选条件。
        </span>
      </div>

      <div className="audit-stats">
        <div className="audit-stat">
          <em>{stats?.total ?? rows.length}</em>
          <span>总记录</span>
        </div>
        <div className="audit-stat ok">
          <em>{okN}</em>
          <span>成功</span>
        </div>
        <div className="audit-stat warn">
          <em>{deniedN}</em>
          <span>被拒绝</span>
        </div>
        <div className="audit-stat err">
          <em>{errN}</em>
          <span>失败</span>
        </div>
        <div className="audit-stat wide">
          <span className="audit-toplabel">高频动作</span>
          <div className="audit-topactions">
            {actions.length === 0 && <span className="audit-muted">暂无</span>}
            {actions.map(([a, n]) => (
              <button
                type="button"
                key={a}
                className={action === a ? 'audit-chip on' : 'audit-chip'}
                onClick={() => setAction(action === a ? '' : a)}
                title={a}
              >
                {actionLabel(a)} <em>{n}</em>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="audit-toolbar">
        <div className="audit-seg">
          {(['', 'ok', 'denied', 'error'] as const).map((r) => (
            <button
              type="button"
              key={r || 'all'}
              className={result === r ? 'on' : ''}
              onClick={() => setResult(r)}
            >
              {r ? RESULT_LABEL[r] : '全部'}
            </button>
          ))}
        </div>
        <input
          className="audit-search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="按 trace_id / 路径 / 细节筛选"
          spellCheck={false}
          aria-label="筛选审计记录"
        />
        <button type="button" className="audit-refresh" onClick={load} disabled={loading}>
          {loading ? '读取中…' : '刷新'}
        </button>
      </div>

      <div className="audit-table" role="table" aria-label="审计记录">
        <div className="audit-row head" role="row">
          <span role="columnheader">时间</span>
          <span role="columnheader">动作</span>
          <span role="columnheader">对象</span>
          <span role="columnheader">结果</span>
          <span role="columnheader">耗时</span>
          <span role="columnheader">trace_id</span>
        </div>
        {shown.length === 0 && (
          <p className="audit-empty">
            {loading ? '正在从服务端读取…' : '这个筛选条件下没有记录。换一个动作或清掉筛选项试试。'}
          </p>
        )}
        {shown.map((r) => (
          <div key={r.id} className="audit-item">
            <button
              type="button"
              className={`audit-row ${r.result}`}
              onClick={() => setOpenId(openId === r.id ? null : r.id)}
              aria-expanded={openId === r.id}
            >
              <span className="audit-time">{timeOf(r.ts)}</span>
              <span className="audit-action">{actionLabel(r.action)}</span>
              <span className="audit-target" title={r.target || r.action}>
                {targetLabel(r.target)}
              </span>
              <span className={`audit-result ${r.result}`}>
                {RESULT_LABEL[r.result] ?? r.result}
                {r.status_code ? <em>{r.status_code}</em> : null}
              </span>
              <span className="audit-latency">{r.latency_ms != null ? `${r.latency_ms}ms` : '—'}</span>
              <span className="audit-trace" title={r.trace_id}>
                {r.trace_id || '—'}
              </span>
            </button>
            {openId === r.id && (
              <div className="audit-detail">
                <div className="audit-detail-meta">
                  <span>IP {r.ip || '—'}</span>
                  <span>UA {r.ua ? r.ua.slice(0, 48) : '—'}</span>
                  <span>动作标识 {r.action}</span>
                </div>
                <pre>{JSON.stringify(r.detail || {}, null, 2)}</pre>
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  )
}