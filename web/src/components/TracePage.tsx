import { useEffect, useMemo, useState } from 'react'
import { obs, useObs, INTENT_LABEL } from '../obs/store'
import type { Audit, ObsEvent, Trace } from '../obs/store'
import {
  ActivityIcon,
  ArrowLeftIcon,
  CodeIcon,
  CopyIcon,
  DownloadIcon,
  EyeIcon,
  ListIcon,
  TrashIcon,
} from './Icons'
import { AuditPanel } from './AuditPanel'

type View = 'human' | 'source'
type Tab = 'audit' | 'trace'

const STATUS_LABEL: Record<string, string> = {
  running: '进行中',
  ok: '成功',
  error: '失败',
  aborted: '已中断',
}

const REWRITE_TRIGGER_LABEL: Record<string, string> = {
  short_query: '问题过短',
  vague: '表述模糊',
  llm_clarify: 'LLM 判定表述模糊',
  judge_query_misparsed: 'judge 判定问题理解偏了',
  already_specific: '已足够具体',
  no_trigger: '未触发',
}

const SPAN_LABEL: Record<string, string> = {
  memory: '会话记忆',
  profile: '长期画像',
  profile_write: '写入记忆',
  intent_ft: '意图识别',
  intent_verify: '意图复核',
  intent_retry: '意图改判',
  intent_abort: '意图不明',
  rewrite: '查询改写',
  decompose: '问题分解',
  route: '通道路由',
  route_detail: '复杂度评估（旧）',
  query_plan: '查询理解',
  decompose_fallback: '分解回退',
  decompose_merge: '子问题合并',
  decompose_sub_rejected: '子问题未准入',
  expand_filters: '补引用放宽',
  reflex: '答案反思',
  reflex_exhausted: '反思兜底',
  context: '上下文',
  judge_guard: '判定兜底',
  explain: '解释决策',
  explain_hint: '解释提示',
  snapshot: '决策快照',
  preference_write: '写入偏好',
  order_refuse: '拒单',
  sql_query: '结构化查询',
  graph_link: '图谱链接',
  graph_local: '图谱局部',
  graph_global: '图谱全局',
  graph_budget: '图谱预算',
  route_target: '目标分流',
  agent_fallback: 'Agent 回退',
  meal_plan_reuse: '复用配餐',
  hyde: '语义扩写',
  retrieve: '多路检索',
  rerank: '重排序',
  critic_retrieval: '检索评估',
  judge: '相关性判定',
  reroute: '改换通道',
  pool: '类目池取样',
  dish_absent: '库里缺货判定',
  relax_filters: '放宽过滤',
  critic_answer: '答案评估',
  answer_check: '答案校验',
  tool_call: '工具调用',
  retry: '检索重试',
  web_search: '联网检索',
  web_fallback: '联网回退',
  answer: '答案生成',
  clarify: '引导式追问',
}

const VERDICT_LABEL: Record<string, string> = {
  relevant: '相关',
  partial: '部分相关',
  irrelevant: '不相关',
}

const CAUSE_LABEL: Record<string, string> = {
  gold_missing: '知识库里根本没有',
  route_wrong: '检索通道选错',
  filters_too_strict: '过滤条件太严',
  query_misparsed: '问题理解偏了',
  corpus_mismatch: '语料口径不匹配',
  mixed_intent: '一个问句里混了多个意图',
  judge_uncertain: '判定拿不准',
}

const ACTION_LABEL: Record<string, string> = {
  accept: '直接采用',
  reroute: '换检索通道',
  relax_filters: '放宽过滤后重试',
  rewrite: '改写问题后重试',
  decompose: '拆成子问题再检索',
  web: '转联网检索',
  clarify: '反问用户',
}

const CHANNEL_LABEL: Record<string, string> = {
  vector: '语义检索',
  keyword: '关键词检索',
  graph: '图谱检索',
  colbert: '词级晚交互',
  pool: '类目池取样',
}

function chanLabel(c: string): string {
  return CHANNEL_LABEL[c] ?? c
}

function chanList(v: unknown): string {
  return Array.isArray(v) ? (v as string[]).map(chanLabel).join(' + ') : '—'
}

function shortDish(id: string): string {
  const parts = id.split('/')
  return parts[parts.length - 1] || id
}

function fmtDuration(start: number, end: number | null): string {
  if (end == null) return '—'
  const ms = Math.max(0, end - start)
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(2)}s`
}

function fmtOffset(start: number, ts: number): string {
  const ms = Math.max(0, ts - start)
  return ms < 1000 ? `+${ms.toFixed(0)}ms` : `+${(ms / 1000).toFixed(2)}s`
}

/** 服务端相对时间优先；旧记录没有 srvTs 时退回前端收包时间。 */
function eventOffset(t: Trace, ev: ObsEvent): number {
  return typeof ev.srvTs === 'number' ? ev.srvTs : Math.max(0, ev.ts - t.startedAt)
}

function orderedEvents(t: Trace): ObsEvent[] {
  return [...t.events].sort(
    (a, b) => eventOffset(t, a) - eventOffset(t, b) || a.seq - b.seq,
  )
}

function fmtCounts(c: unknown): string {
  if (!c || typeof c !== 'object') return '—'
  return Object.entries(c as Record<string, number>)
    .map(([k, v]) => `${k} ${v}`)
    .join(' · ')
}

function fmtLatency(c: unknown): string {
  if (!c || typeof c !== 'object') return '—'
  return Object.entries(c as Record<string, number>)
    .map(([k, v]) => `${k} ${v}ms`)
    .join(' · ')
}

function describeSpan(d: Record<string, unknown>): string {
  switch (d.span) {
    case 'memory': {
      const turns = d.turns ?? 0
      return `读取会话记忆（${turns} 轮${d.summarized ? '，含滚动摘要' : ''}）`
    }
    case 'profile':
      return `长期画像 ${d.items} 条${
        Array.isArray(d.exclusions) && d.exclusions.length > 0
          ? `，硬性忌口 ${(d.exclusions as string[]).join('、')}`
          : ''
      }${
        Array.isArray(d.preference_terms) && d.preference_terms.length > 0
          ? `，排序偏好 ${(d.preference_terms as string[]).join('、')}`
          : ''
      }`
    case 'profile_write':
      return `把本轮偏好写进长期记忆（${d.items} 条）`
    case 'intent_ft': {
      const conf = typeof d.conf === 'number' ? (d.conf as number).toFixed(3) : '—'
      const uncertain = d.uncertain ? '，置信不足 → 交 LLM 复核' : ''
      return `分类器初判 ${d.label ?? '—'}（置信 ${conf}${uncertain}）`
    }
    case 'intent_verify': {
      if (d.skipped) return `第 ${d.attempt} 次复核跳过（模型不可用，沿用初判）`
      const ok = d.agreed ? '同意初判' : `改判为 ${d.llm ?? '—'}`
      return `LLM 复核第 ${d.attempt} 次：${ok}${d.reason ? `——“${d.reason}”` : ''}`
    }
    case 'intent_retry':
      return `改判 ${d.before} → ${d.after}（第 ${d.attempt} 次复核）`
    case 'intent_abort':
      return `复核 ${d.attempts} 次仍不一致，转成反问用户`
    case 'hyde':
      return `语义扩写：原问题太抽象，先写一段“想象中的菜”再拿去检索${d.used ? '' : '（未采用）'}`
    case 'judge': {
      const n = Array.isArray(d.usable_ids) ? (d.usable_ids as string[]).length : 0
      const verdict = VERDICT_LABEL[d.verdict as string] ?? (d.verdict as string)
      const scope = d.scope === 'sub' ? `子问题「${d.sub ?? '—'}」` : ''
      return `${scope}相关性判定：${verdict}（${CAUSE_LABEL[d.cause as string] ?? d.cause}）→ ${
        ACTION_LABEL[d.action as string] ?? d.action
      }${n ? `，可用 ${n} 篇` : ''}`
    }
    case 'reroute': {
      return `改换检索通道：${chanList(d.channels)}（${d.reason ?? '—'}）`
    }
    case 'pool':
      return `类目池取样（${(Array.isArray(d.categories) ? (d.categories as string[]).join('/') : '—')}）· 池内 ${d.pool_size ?? 0} 道，取回 ${d.count ?? 0} 道`
    case 'dish_absent':
      return `库里没有「${d.dish || '—'}」这道菜（候选 ${d.candidates ?? 0} 条都对不上）→ 不拿同类菜顶替，转联网`
    case 'relax_filters':
      return `放宽难度偏好（丢弃「${d.dropped ?? '—'}」）；时间/厨具/类目/主食材/忌口保留`
    case 'expand_filters':
      return `补引用重检索：保留时间/厨具/难度/主食材/忌口，只放宽「${
        Array.isArray(d.dropped) && (d.dropped as string[]).length
          ? (d.dropped as string[]).join('、')
          : '无'
      }」`
    case 'answer_check': {
      const bad = Array.isArray(d.failed) ? (d.failed as string[]) : []
      return `答案校验：${d.passed ? '全部通过' : `未通过 ${bad.join('、')}`}`
    }
    case 'rewrite': {
      const n = Array.isArray(d.candidates) ? d.candidates.length : 0
      const trigger = REWRITE_TRIGGER_LABEL[d.trigger as string] ?? (d.trigger as string)
      const adopted = d.adopted === true ? '已采用' : '未采用'
      return `查询改写（${trigger}）· 生成 ${n} 条候选 · ${adopted}${
        d.adopted && n ? `：${(d.candidates as string[])[0]}` : ''
      }`
    }
    case 'query_plan': {
      const bits = [d.clear ? '表述明确，不改写' : '表述模糊']
      if (d.rewritten) bits.push(`改写为「${d.rewritten}」`)
      if (d.complex) {
        const n = Array.isArray(d.sub_questions) ? (d.sub_questions as string[]).length : 0
        bits.push(`复杂问题，拆 ${n} 个子问题`)
      }
      return `查询理解：${bits.join('；')}（${d.source ?? 'rule'}）${
        d.reason ? `——“${d.reason}”` : ''
      }`
    }
    case 'decompose': {
      const subs = Array.isArray(d.sub_questions) ? (d.sub_questions as string[]) : []
      const text = subs
        .map((x) => (typeof x === 'string' ? x : (x as { sub?: string }).sub ?? ''))
        .filter(Boolean)
      return `问题分解为 ${d.count ?? text.length} 个子问题${
        d.adopted ? '（已并行检索）' : ''
      }${text.length ? `：${text.join('；')}` : ''}`
    }
    case 'decompose_merge':
      return `子问题合并：${d.sub_questions ?? 0} 个子问题，接受 ${d.accepted_subs ?? '—'} / 拒绝 ${
        d.rejected_subs ?? '—'
      }，得到 ${d.results ?? 0} 条结果 / ${d.citations ?? 0} 条引用`
    case 'decompose_sub_rejected':
      return `子问题「${d.sub ?? '—'}」未通过准入：${VERDICT_LABEL[d.verdict as string] ?? d.verdict}${
        d.note ? `——“${d.note}”` : ''
      }`
    case 'reflex_exhausted': {
      const failed = Array.isArray(d.failed) ? (d.failed as string[]) : []
      return `反思达到上限仍有未通过项${failed.length ? `（${failed.join('、')}）` : ''}，不交付改版答案，转为兜底说明`
    }
    case 'decompose_fallback':
      return `分解回退：${d.reason ?? '子问题检索失败'}`
    case 'reflex': {
      const failed = Array.isArray(d.failed) ? (d.failed as string[]) : []
      return `答案反思 → ${ACTION_LABEL[d.action as string] ?? d.action}${
        failed.length ? `（失败项：${failed.join('、')}）` : ''
      }${d.llm_checked ? '，含 LLM 相关性检查' : ''}`
    }
    case 'context':
      return `上下文：在聊「${d.active_dish ?? '—'}」${
        d.ctx_dish ? `，本轮话题「${d.ctx_dish}」` : ''
      }，意图 ${d.intent ?? '—'}${d.dish_name ? `，菜名「${d.dish_name}」` : ''}`
    case 'judge_guard': {
      const dropped = Array.isArray(d.dropped) ? (d.dropped as string[]) : []
      return `判定兜底：剔除 ${dropped.length} 道不满足硬约束的菜${
        d.fallback ? '，并用确定性候选保底' : ''
      }`
    }
    case 'explain':
      return `解释上一轮决策：${d.hit ? '命中快照' : '没有可用快照'}（候选 ${d.candidates ?? 0} 道）`
    case 'explain_hint':
      return `解释提示：可追问「${d.dish ?? '—'}」为什么排在前面`
    case 'snapshot':
      return `保存决策快照：候选 ${d.candidates ?? 0} 道，推荐「${d.recommended ?? '—'}」`
    case 'preference_write':
      return `写入长期偏好 ${Array.isArray(d.items) ? (d.items as unknown[]).length : 0} 条`
    case 'order_refuse':
      return `拒绝下单类请求：${d.text ?? '—'}`
    case 'sql_query':
      return `结构化查询：模板 ${d.template ?? '—'}，表 ${d.table ?? '—'}，返回 ${d.rows ?? 0} 行`
    case 'graph_link':
      return `图谱实体链接：食材 ${Array.isArray(d.ingredients) ? (d.ingredients as string[]).join('、') : '—'}${
        d.latency_ms != null ? ` · ${d.latency_ms}ms` : ''
      }`
    case 'graph_local':
      return `图谱局部查询：命中 ${d.hits ?? d.pinned ?? 0} 条${
        d.latency_ms != null ? ` · ${d.latency_ms}ms` : ''
      }`
    case 'graph_global':
      return `图谱全局查询：社区 ${Array.isArray(d.communities) ? (d.communities as unknown[]).length : 0} 个${
        d.latency_ms != null ? ` · ${d.latency_ms}ms` : ''
      }`
    case 'graph_budget':
      return `图谱证据预算：${d.evidence_chars ?? 0} 字符，三元组 ${d.triples ?? 0} 条，保底 ${d.pinned ?? 0} 道`
    case 'route_target':
      return `目标分流 → ${d.target ?? '—'}（${d.reason ?? '—'}）`
    case 'agent_fallback':
      return `Agent 工具循环失败，回退 workflow（${d.reason ?? '—'}）`
    case 'meal_plan_reuse':
      return `复用上一轮配餐：${d.dishes ?? 0} 道菜`
    case 'route': {
      const cats = Array.isArray(d.categories) && d.categories.length ? ` · 类目 ${(d.categories as string[]).join('/')}` : ''
      const why = Array.isArray(d.why) ? (d.why as string[]).join('、') : ''
      const complexity = typeof d.complexity === 'number'
        ? ` · 复杂度 ${d.complexity}/5${why ? `（${why}）` : ''}`
        : ''
      return `通道路由 → ${chanList(d.channels) || d.target}${cats}${complexity}（${d.reason ?? ''}）`
    }
    case 'route_detail': {
      const why = Array.isArray(d.why) ? (d.why as string[]).join('、') : '—'
      return `复杂度 ${d.complexity ?? 0}/5（${why}）→ ${chanList(d.channels)}`
    }
    case 'retrieve': {
      const f = (d.filters ?? {}) as Record<string, unknown>
      const constraints = [
        f.max_time_minutes ? `≤${f.max_time_minutes}分钟` : '',
        Array.isArray(f.tools) && (f.tools as string[]).length
          ? `厨具 ${(f.tools as string[]).join('/')}`
          : '',
        Array.isArray(f.include_ingredients) && (f.include_ingredients as string[]).length
          ? `食材 ${(f.include_ingredients as string[]).join('/')}`
          : '',
        Array.isArray(f.exclude_ingredients) && (f.exclude_ingredients as string[]).length
          ? `排除 ${(f.exclude_ingredients as string[]).join('/')}`
          : '',
      ].filter(Boolean).join('、')
      const extra = [
        constraints ? `约束 ${constraints}` : '',
        d.filtered_out ? `过滤掉 ${d.filtered_out} 条` : '',
        d.filters_relaxed ? '过滤条件已自动放宽' : '',
        Array.isArray(d.notes) && (d.notes as string[]).length ? (d.notes as string[]).join(' · ') : '',
      ]
        .filter(Boolean)
        .join(' · ')
      return `多路检索（${chanList(d.channels)}）${extra ? ` · ${extra}` : ''}`
    }
    case 'rerank': {
      const n = Array.isArray(d.candidates) ? d.candidates.length : 0
      return `重排序（${d.method}）· 保留 ${n} 篇${d.degraded ? '（降级：按融合顺序）' : ''}`
    }
    case 'critic_retrieval':
      return `检索评估：${d.sufficient ? '充分' : '不充分'} → ${d.action}`
    case 'critic_answer': {
      const failed = Array.isArray(d.failed_checks) ? (d.failed_checks as string[]) : []
      return `答案评估：${d.accepted ? '通过' : '未通过'} → ${ACTION_LABEL[d.action as string] ?? d.action}${
        failed.length ? `（失败项：${failed.join('、')}）` : ''
      }${d.llm_checked ? '，含 LLM 相关性检查' : ''}`
    }
    case 'tool_call':
      return `调用工具 ${d.tool}${d.ok ? '' : '（失败）'}`
    case 'retry':
      return `检索重试：改用「${d.adopted}」（${d.reason}）`
    case 'web_search': {
      const head = `联网检索（${d.provider}）「${d.query ?? ''}」`
      if (d.error)
        return `${head} 失败：${d.error}${d.error_message ? `（${d.error_message}）` : ''}`
      if (d.configured === false) return `${head} 未配置`
      const bits = [
        `${d.count ?? 0} 条`,
        `${d.took_ms ?? 0}ms`,
        d.cached ? '命中缓存' : '',
        d.query_filtered ? '已剔除敏感/偏好子句' : '',
        d.redacted ? '已脱敏出网' : '',
        d.adopted === false ? '未采用' : '已采用',
      ]
      return `${head} → ${bits.filter(Boolean).join(' · ')}（触发原因：${d.reason ?? 'kb_insufficient'}）`
    }
    case 'web_fallback':
      return `联网没拿到结果（${d.error}），回退本地作答`
    case 'answer':
      return `生成回答（${d.mode}${d.source === 'web' ? '，来源网络' : '，来源本地'}，${d.chars} 字）`
    case 'clarify':
      return `引导式追问：${d.question}`
    default:
      return String(d.span ?? 'trace')
  }
}

function describeEvent(ev: ObsEvent): string {
  const d = ev.data as Record<string, unknown>
  switch (ev.event) {
    case 'request_start':
      return '收到提问，开始处理'
    case 'intent':
      if (d?.phase === 'classifying') return '正在识别意图…'
      if (d?.type) {
        const label = INTENT_LABEL[d.type as string] ?? (d.type as string)
        const conf = typeof d.confidence === 'number' ? `（置信度 ${d.confidence}）` : ''
        return `识别意图：${label}${conf}`
      }
      return '意图识别'
    case 'trace':
      return describeSpan(d)
    case 'citation':
      return `命中 ${(d?.citations as unknown[] | undefined)?.length ?? 0} 条引用`
    case 'source': {
      if (d?.phase === 'searching') return String(d?.note ?? '本地没找到，正在联网检索…')
      const n = typeof d?.count === 'number' ? `，${d.count} 条` : ''
      return `来源：${d?.source === 'web' ? '网络检索（未经本地校验）' : '本地菜谱库'}${n}`
    }
    case 'delta':
      return `生成回答（${((d?.text as string | undefined) ?? '').length} 字）`
    case 'done':
      return d?.degraded ? '回答完成（降级模式）' : '回答完成'
    case 'error':
      return `出错：${(d?.code as string | undefined) ?? '未知错误'}`
    case 'aborted':
      return '生成被用户中断'
    default:
      return ev.event
  }
}

function eventClass(ev: ObsEvent): string {
  if (ev.event === 'error') return 'error'
  if (ev.event !== 'trace') return ''
  const span = (ev.data as Record<string, unknown>).span
  if (
    span === 'retrieve' ||
    span === 'rerank' ||
    span === 'web_search' ||
    span === 'web_fallback' ||
    span === 'hyde' ||
    span === 'reroute' ||
    span === 'relax_filters' ||
    span === 'pool'
  )
    return 'retrieval'
  if (span === 'critic_retrieval' || span === 'critic_answer' || span === 'judge') return 'critic'
  if (
    span === 'intent_ft' ||
    span === 'intent_verify' ||
    span === 'intent_retry' ||
    span === 'intent_abort'
  )
    return 'intent'
  if (span === 'answer_check') return 'critic'
  return 'agentic'
}

interface Props {
  onBack: () => void
}

export function TracePage({ onBack }: Props) {
  const state = useObs()
  const [view, setView] = useState<View>('human')
  const [tab, setTab] = useState<Tab>('audit')
  const [filter, setFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState<'all' | 'ok' | 'error' | 'running'>('all')
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  const traces = state.traces
  const audits = state.audits

  const filteredTraces = useMemo(() => {
    const q = filter.trim().toLowerCase()
    let list = traces
    if (selectedTraceId) list = list.filter((t) => t.id === selectedTraceId || t.traceId === selectedTraceId)
    if (statusFilter !== 'all') list = list.filter((t) => t.status === statusFilter)
    if (q) {
      list = list.filter(
        (t) =>
          t.traceId.toLowerCase().includes(q) ||
          t.query.toLowerCase().includes(q) ||
          t.sessionId.toLowerCase().includes(q),
      )
    }
    return list
  }, [traces, filter, selectedTraceId, statusFilter])

  const filteredAudits = useMemo(() => {
    const q = filter.trim().toLowerCase()
    if (!q) return audits
    return audits.filter(
      (a) =>
        a.traceId.toLowerCase().includes(q) ||
        a.sessionId.toLowerCase().includes(q) ||
        a.message.toLowerCase().includes(q) ||
        a.kind.toLowerCase().includes(q),
    )
  }, [audits, filter])

  const stats = useMemo(() => {
    const ok = traces.filter((t) => t.status === 'ok').length
    const err = traces.filter((t) => t.status === 'error').length
    const running = traces.filter((t) => t.status === 'running').length
    return { total: traces.length, ok, err, running, audits: audits.length }
  }, [traces, audits])

  const selectTrace = (id: string) => {
    setSelectedTraceId(id)
    setTab('trace')
  }

  const copyAll = async () => {
    try {
      await navigator.clipboard.writeText(obs.exportJSON())
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      // 剪贴板不可用时静默
    }
  }

  const downloadAll = () => {
    const blob = new Blob([obs.exportJSON()], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `trace-audit-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="obs-page">
      <header className="obs-top">
        <button type="button" className="icon-btn" onClick={onBack} aria-label="返回对话">
          <ArrowLeftIcon />
        </button>
        <span className="obs-mark" aria-hidden="true">
          <ActivityIcon width={18} height={18} />
        </span>
        <div className="obs-title">
          <strong>链路与审计日志</strong>
          <span>Trace · Audit</span>
        </div>
        <div className="obs-top-actions">
          <div className="obs-seg" role="tablist" aria-label="视图模式">
            <button
              type="button"
              className={view === 'human' ? 'on' : ''}
              onClick={() => setView('human')}
              aria-pressed={view === 'human'}
            >
              <EyeIcon width={14} height={14} />
              自然语言
            </button>
            <button
              type="button"
              className={view === 'source' ? 'on' : ''}
              onClick={() => setView('source')}
              aria-pressed={view === 'source'}
            >
              <CodeIcon width={14} height={14} />
              源码
            </button>
          </div>
          <button type="button" className="icon-btn" onClick={copyAll} aria-label="复制全部 JSON" title="复制全部 JSON">
            {copied ? <span className="obs-copied">已复制</span> : <CopyIcon />}
          </button>
          <button type="button" className="icon-btn" onClick={downloadAll} aria-label="下载 JSON" title="下载 JSON">
            <DownloadIcon />
          </button>
          <button
            type="button"
            className="icon-btn danger"
            onClick={() => obs.clear()}
            aria-label="清空日志"
            title="清空日志"
          >
            <TrashIcon />
          </button>
        </div>
      </header>

      <div className="obs-body">
        {tab === 'trace' && (
        <section className="obs-stats">
          <button
            type="button"
            className={`obs-stat ${statusFilter === 'all' ? 'active' : ''}`}
            onClick={() => { setStatusFilter('all'); setSelectedTraceId(null) }}
          >
            <em>{stats.total}</em>
            <span>全部</span>
          </button>
          <button
            type="button"
            className={`obs-stat ${statusFilter === 'ok' ? 'active' : ''}`}
            onClick={() => { setStatusFilter('ok'); setSelectedTraceId(null) }}
          >
            <em className={stats.ok ? 'ok' : ''}>{stats.ok}</em>
            <span>成功</span>
          </button>
          <button
            type="button"
            className={`obs-stat ${statusFilter === 'error' ? 'active' : ''}`}
            onClick={() => { setStatusFilter('error'); setSelectedTraceId(null) }}
          >
            <em className={stats.err ? 'err' : ''}>{stats.err}</em>
            <span>失败</span>
          </button>
          <button
            type="button"
            className={`obs-stat ${statusFilter === 'running' ? 'active' : ''}`}
            onClick={() => { setStatusFilter('running'); setSelectedTraceId(null) }}
          >
            <em className={stats.running ? 'run' : ''}>{stats.running}</em>
            <span>进行中</span>
          </button>
        </section>
        )}

        <div className="obs-toolbar">
          <div className="obs-tabs" role="tablist" aria-label="日志类型">
            <button
              type="button"
              className={tab === 'audit' ? 'on' : ''}
              onClick={() => setTab('audit')}
              aria-pressed={tab === 'audit'}
            >
              <ListIcon width={14} height={14} />
              审计日志
              <span className="obs-tab-count">服务端</span>
            </button>
            <button
              type="button"
              className={tab === 'trace' ? 'on' : ''}
              onClick={() => setTab('trace')}
              aria-pressed={tab === 'trace'}
            >
              <ActivityIcon width={14} height={14} />
              链路 Trace
              <span className="obs-tab-count">{traces.length}</span>
            </button>
          </div>
          <label className="obs-filter">
            <input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="按 trace_id / 会话 / 关键词筛选"
              spellCheck={false}
              aria-label="筛选日志"
            />
            {selectedTraceId && tab === 'trace' && (
              <button type="button" className="obs-reset" onClick={() => setSelectedTraceId(null)}>
                清除选中
              </button>
            )}
          </label>
        </div>

        <main className="obs-content">
          {view === 'source' && tab === 'trace' ? (
            <SourceView tab={tab} traces={filteredTraces} audits={filteredAudits} />
          ) : tab === 'audit' ? (
            <AuditPanel />
          ) : (
            <TraceList traces={filteredTraces} selected={selectedTraceId} onSelectTrace={selectTrace} />
          )}
        </main>
      </div>
    </div>
  )
}

function SourceView({
  tab,
  traces,
  audits,
}: {
  tab: Tab
  traces: Trace[]
  audits: Audit[]
}) {
  const payload = tab === 'audit'
    ? audits
    : traces.map((t) => ({ ...t, events: orderedEvents(t) }))
  const heading = tab === 'audit' ? '审计日志（原始 JSON）' : '链路 Trace（原始 JSON）'
  return (
    <section className="obs-source">
      <div className="obs-source-head">
        <span className="obs-source-title">{heading}</span>
        <span className="obs-source-count">{payload.length} 条</span>
      </div>
      <pre className="obs-code">{JSON.stringify(payload, null, 2)}</pre>
    </section>
  )
}

function TraceList({
  traces,
  selected,
  onSelectTrace,
}: {
  traces: Trace[]
  selected: string | null
  onSelectTrace: (id: string) => void
}) {
  if (traces.length === 0) {
    return <EmptyState hint="还没有链路记录。回到对话页发一条消息，就会生成一条带 trace_id 的完整链路。" />
  }
  return (
    <ul className="obs-trace-list">
      {traces.map((t) => (
        <TraceCard
          key={t.id}
          trace={t}
          isSelected={Boolean(selected && (t.id === selected || t.traceId === selected))}
          onSelectTrace={onSelectTrace}
        />
      ))}
    </ul>
  )
}

function TraceCard({
  trace: t,
  isSelected,
  onSelectTrace,
}: {
  trace: Trace
  isSelected: boolean
  onSelectTrace: (id: string) => void
}) {
  // 默认折叠；进行中的链路自动展开，被选中（从搜索/审计跳转）时也展开
  const [open, setOpen] = useState(t.status === 'running')
  useEffect(() => {
    if (isSelected) setOpen(true)
  }, [isSelected])

  return (
    <li className={`obs-trace ${isSelected ? 'selected' : ''} ${open ? 'expanded' : 'collapsed'}`}>
      <div className="obs-trace-head">
        <span className={`obs-badge status-${t.status}`}>{STATUS_LABEL[t.status]}</span>
        <button
          type="button"
          className="obs-trace-id"
          onClick={() => onSelectTrace(t.traceId)}
          title={t.traceId}
        >
          trace_id: {t.traceId}
        </button>
        <span className="obs-duration">{fmtDuration(t.startedAt, t.finishedAt)}</span>
        {t.degraded && <span className="obs-badge degraded">降级</span>}
        <button
          type="button"
          className="obs-expand"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
        >
          {open ? '收起' : '展开'}
          <span className={`obs-expand-arrow ${open ? 'up' : ''}`} aria-hidden="true">▾</span>
        </button>
      </div>
      <p className="obs-query">“{t.query}”</p>
      <TraceFlow trace={t} />
      {open && (
        <>
          <ol className="obs-timeline">
            {orderedEvents(t).map((ev) => (
              <li key={ev.seq} className={`obs-event ${eventClass(ev)}`}>
                <span className="obs-dot" aria-hidden="true" />
                <span className="obs-event-ts">{fmtOffset(0, eventOffset(t, ev))}</span>
                <span className="obs-event-desc">
                  {ev.event === 'trace' ? <span className="obs-span-label">{spanLabel(ev)}</span> : null}
                  {describeEvent(ev)}
                </span>
                {ev.event === 'trace' && <SpanDetail ev={ev} />}
              </li>
            ))}
          </ol>
          <TraceRaw trace={t} />
        </>
      )}
    </li>
  )
}

function spanLabel(ev: ObsEvent): string {
  const span = (ev.data as Record<string, unknown>).span as string | undefined
  return span ? (SPAN_LABEL[span] ?? span) : '链路'
}

/** 一条 trace 的「一句话链路」：意图→复核→通道→检索→重排→判定→来源→作答 */
function buildFlow(trace: Trace): Array<{ k: string; v: string; tone?: string }> {
  const last: Record<string, Record<string, unknown>> = {}
  let intent: Record<string, unknown> | null = null
  for (const ev of orderedEvents(trace)) {
    const d = (ev.data ?? {}) as Record<string, unknown>
    if (ev.event === 'trace' && typeof d.span === 'string') last[d.span] = d
    if (ev.event === 'intent' && d.type) intent = d
  }
  const steps: Array<{ k: string; v: string; tone?: string }> = []
  if (intent) {
    steps.push({ k: '意图', v: INTENT_LABEL[intent.type as string] ?? String(intent.type) })
  }
  if (last.intent_ft) {
    const conf = typeof last.intent_ft.conf === 'number' ? ` ${(last.intent_ft.conf as number).toFixed(2)}` : ''
    steps.push({ k: '初判', v: `${last.intent_ft.label ?? ''}${conf}` })
  }
  if (last.intent_verify) {
    steps.push({
      k: '复核',
      v: last.intent_verify.agreed ? '一致' : `改判 ${last.intent_verify.llm ?? ''}`,
      tone: last.intent_verify.agreed ? '' : 'warn',
    })
  }
  if (last.query_plan) {
    const q = last.query_plan
    const bits = [q.clear ? '清晰' : '模糊']
    if (q.rewritten) bits.push('已改写')
    if (q.complex) bits.push(`拆 ${((q.sub_questions as unknown[]) ?? []).length} 问`)
    steps.push({ k: '理解', v: bits.join(' · '), tone: q.clear ? '' : 'warn' })
  }
  if (last.route) {
    const chans = ((last.route.channels as string[]) ?? []).map(chanLabel).join(' + ')
    steps.push({ k: '通道', v: chans || '无需检索' })
  }
  const complexity = last.route?.complexity ?? last.route_detail?.complexity
  if (typeof complexity === 'number') {
    steps.push({ k: '复杂度', v: `${complexity}/5`, tone: complexity >= 2 ? 'warn' : '' })
  }
  if (last.retrieve) steps.push({ k: '检索', v: fmtCounts(last.retrieve.channel_counts) })
  if (last.pool) steps.push({ k: '类目池', v: `${last.pool.count ?? 0} 道` })
  if (last.rerank) {
    const n = ((last.rerank.candidates as unknown[]) ?? []).length
    steps.push({ k: '重排', v: `${n} 篇` })
  }
  if (last.judge) {
    steps.push({
      k: '判定',
      v: `${VERDICT_LABEL[last.judge.verdict as string] ?? last.judge.verdict} · ${
        ACTION_LABEL[last.judge.action as string] ?? last.judge.action
      }`,
    })
  }
  if (last.web_search) {
    steps.push({
      k: '联网',
      v: last.web_search.adopted === false ? '未采用' : '已采用',
      tone: last.web_search.adopted === false ? 'warn' : '',
    })
  }
  if (last.answer) {
    const web = last.answer.source === 'web'
    steps.push({ k: '作答', v: `${last.answer.mode ?? ''} · ${last.answer.chars ?? 0} 字`, tone: web ? 'warn' : '' })
  }
  return steps
}

function TraceFlow({ trace }: { trace: Trace }) {
  const steps = useMemo(() => buildFlow(trace), [trace])
  if (steps.length === 0) return null
  return (
    <div className="obs-flow" aria-label="链路概览">
      {steps.map((s, i) => (
        <span className="obs-flow-item" key={`${s.k}-${i}`}>
          <span className="obs-flow-k">{s.k}</span>
          <span className={`obs-flow-v ${s.tone ?? ''}`}>{s.v}</span>
          {i < steps.length - 1 && (
            <span className="obs-flow-arrow" aria-hidden="true">
              →
            </span>
          )}
        </span>
      ))}
    </div>
  )
}

function SpanDetail({ ev }: { ev: ObsEvent }) {
  const d = ev.data as Record<string, unknown>
  switch (d.span) {
    case 'intent_ft': {
      const cands = (d.candidates as Array<{ label: string; p: number }>) ?? []
      const top = cands.length ? cands[0].p : 0
      return (
        <div className="obs-span-detail">
          <KV k="初判" v={String(d.label ?? '—')} />
          <KV
            k="置信 / 领先度"
            v={`${typeof d.conf === 'number' ? (d.conf as number).toFixed(3) : '—'} / ${
              typeof d.margin === 'number' ? (d.margin as number).toFixed(3) : '—'
            }`}
          />
          <KV k="判定来源" v={d.uncertain ? '置信不足，需要复核' : '置信足够，直接采用'} />
          {cands.length > 0 && (
            <div className="obs-bars">
              {cands.map((c) => (
                <div className="obs-bar" key={c.label}>
                  <span className="obs-bar-label">{c.label}</span>
                  <span className="obs-bar-track">
                    <span
                      className="obs-bar-fill"
                      style={{ width: `${Math.max(2, Math.round((c.p / (top || 1)) * 100))}%` }}
                    />
                  </span>
                  <em className="obs-bar-num">{c.p.toFixed(3)}</em>
                </div>
              ))}
            </div>
          )}
        </div>
      )
    }

    case 'intent_verify':
      return (
        <div className="obs-span-detail">
          <KV k="第几次复核" v={String(d.attempt ?? '—')} />
          <KV k="分类器判断" v={String(d.ft ?? '—')} />
          <KV k="LLM 判断" v={String(d.llm ?? '—')} />
          <KV k="是否一致" v={d.agreed ? '一致，采纳' : '不一致，按 LLM 改判'} />
          {typeof d.confidence === 'number' && <KV k="LLM 置信" v={String(d.confidence)} />}
          {d.reason ? <KV k="判断理由" v={String(d.reason)} /> : null}
        </div>
      )

    case 'intent_retry':
      return (
        <div className="obs-span-detail">
          <KV k="改判前" v={String(d.before ?? '—')} />
          <KV k="改判后" v={String(d.after ?? '—')} />
          <KV k="复核策略" v={String(d.strategy ?? '—')} />
        </div>
      )

    case 'intent_abort':
      return (
        <div className="obs-span-detail">
          <KV k="复核次数" v={String(d.attempts ?? 3)} />
          <p className="obs-note">连续多次复核都没收敛，系统不再猜，转成反问让用户补充。</p>
        </div>
      )

    case 'hyde':
      return (
        <div className="obs-span-detail">
          <KV k="扩写后用于检索的文本" v={String(d.hypothetical ?? '—')} />
          <p className="obs-note">用户只说了想要的“感觉”，没有具体菜名，先把这种感觉写成一段像菜谱的话，再去比对向量。</p>
        </div>
      )

    case 'judge': {
      const ids = (d.usable_ids as string[]) ?? []
      return (
        <div className="obs-span-detail">
          <div className="obs-chip-row">
            <span className={`obs-verdict v-${String(d.verdict)}`}>
              {VERDICT_LABEL[d.verdict as string] ?? String(d.verdict)}
            </span>
            <span className="obs-tag">原因：{CAUSE_LABEL[d.cause as string] ?? String(d.cause)}</span>
            <span className="obs-tag">处置：{ACTION_LABEL[d.action as string] ?? String(d.action)}</span>
            {typeof d.confidence === 'number' && <span className="obs-tag">置信 {(d.confidence as number).toFixed(2)}</span>}
            <span className="obs-tag">{d.source === 'llm' ? '模型判定' : '规则兜底'}</span>
          </div>
          {d.note ? <KV k="判定说明" v={String(d.note)} /> : null}
          {ids.length > 0 && (
            <div className="obs-doc-list">
              {ids.map((id, i) => (
                <div className="obs-doc" key={`${id}-${i}`}>
                  <span className="obs-doc-rank">{i + 1}</span>
                  <span className="obs-doc-name">{shortDish(id)}</span>
                  <span className="obs-doc-channel">放行</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )
    }

    case 'reroute':
      return (
        <div className="obs-span-detail">
          <div className="obs-chip-row">
            {((d.channels as string[]) ?? []).map((c) => (
              <span className="obs-tag" key={c}>
                {c}
              </span>
            ))}
          </div>
          <KV k="换通道原因" v={String(d.reason ?? '—')} />
        </div>
      )

    case 'relax_filters':
      return (
        <div className="obs-span-detail">
          <KV k="被丢弃的过滤条件" v={String(d.dropped ?? '—')} />
          <p className="obs-note">这条条件把候选全筛没了，系统自动放宽后重试一次。</p>
        </div>
      )

    case 'answer_check': {
      const bad = (d.failed as string[]) ?? []
      return (
        <div className="obs-span-detail">
          <KV k="校验结果" v={d.passed ? '全部通过' : `${bad.length} 项未通过`} />
          {bad.length > 0 && (
            <div className="obs-chip-row">
              {bad.map((x) => (
                <span className="obs-tag" key={x}>
                  {x}
                </span>
              ))}
            </div>
          )}
        </div>
      )
    }

    case 'profile_write':
      return (
        <div className="obs-span-detail">
          <KV k="写入条目" v={String(d.items ?? 0)} />
          <p className="obs-note">从这句里抽出的喜好/忌口，已经落到长期画像表，下次提问会自动带上。</p>
        </div>
      )

    case 'rewrite':
      return (
        <div className="obs-span-detail">
          <KV k="原始问题" v={String(d.original ?? '')} />
          {Array.isArray(d.candidates) && d.candidates.length > 0 && (
            <div className="obs-kv">
              <span className="obs-kv-k">改写候选</span>
              <div className="obs-chip-row">
                {(d.candidates as string[]).map((c) => (
                  <span className="obs-tag" key={c}>{c}</span>
                ))}
              </div>
            </div>
          )}
          {!d.adopted && <p className="obs-note">本次仅记录候选，未用于实际检索</p>}
        </div>
      )

    case 'decompose':
      return (
        <div className="obs-span-detail">
          <div className="obs-kv">
            <span className="obs-kv-k">子问题</span>
            <div className="obs-chip-row">
              {((d.sub_questions as Array<{ sub: string; parallel: boolean }>) ?? []).map((s) => (
                <span className="obs-tag" key={s.sub}>
                  {s.sub}{s.parallel ? ' · 并行' : ''}
                </span>
              ))}
            </div>
          </div>
        </div>
      )

    case 'route':
      return (
        <div className="obs-span-detail">
          <div className="obs-kv">
            <span className="obs-kv-k">选用通道</span>
            <div className="obs-chip-row">
              {((d.channels as string[]) ?? []).map((c) => (
                <span className="obs-tag" key={c}>{chanLabel(c)}</span>
              ))}
            </div>
          </div>
          <KV k="路由理由" v={String(d.reason ?? '—')} />
          {Array.isArray(d.categories) && (d.categories as string[]).length > 0 && (
            <KV k="识别出的类目" v={(d.categories as string[]).join('、')} />
          )}
          {d.uncertain ? <KV k="置信状态" v="意图不确定，三路全上兜底" /> : null}
        </div>
      )

    case 'retrieve':
      return (
        <div className="obs-span-detail">
          {d.query ? <KV k="实际送入检索的文本" v={String(d.query)} /> : null}
          <div className="obs-kv">
            <span className="obs-kv-k">通道</span>
            <div className="obs-chip-row">
              {((d.channels as string[]) ?? []).map((c) => (
                <span className="obs-tag" key={c}>{chanLabel(c)}</span>
              ))}
            </div>
          </div>
          <KV k="各通道命中" v={fmtCounts(d.channel_counts)} />
          <KV k="各通道耗时" v={fmtLatency(d.latency_ms)} />
          {d.filtered_out ? <KV k="结构化过滤" v={`按类目/用时/用料/忌口剔除 ${d.filtered_out} 条`} /> : null}
          {d.filters_relaxed ? (
            <p className="obs-note">候选被筛空了，已放宽食材/时间/难度条件重试一次，类目与忌口仍然保留。</p>
          ) : null}
          {Array.isArray(d.notes) && (d.notes as string[]).length ? (
            <p className="obs-note">{(d.notes as string[]).join('；')}</p>
          ) : null}
        </div>
      )

    case 'route_detail':
      return (
        <div className="obs-span-detail">
          <KV k="复杂度评分" v={`${d.complexity ?? 0} / 5（≥2 判复杂，补词级晚交互）`} />
          <KV k="判断依据" v={(Array.isArray(d.why) ? (d.why as string[]) : []).join('、') || '常规问题'} />
          <div className="obs-kv">
            <span className="obs-kv-k">最终通道</span>
            <div className="obs-chip-row">
              {((d.channels as string[]) ?? []).map((c) => (
                <span className="obs-tag" key={c}>{chanLabel(c)}</span>
              ))}
            </div>
          </div>
          <p className="obs-note">
            复杂分来自句长、约束个数、对比词、多子问题、意图置信度五项，各 1 分；到 2 分才额外挂上词级晚交互（ColBERT 式
            MaxSim），避免简单问句也付这份算力。
          </p>
        </div>
      )

    case 'rerank':
      return (
        <div className="obs-span-detail">
          {d.query ? <KV k="重排依据的问题" v={String(d.query)} /> : null}
          <div className="obs-doc-list">
            {((d.candidates as Array<{ dish_id: string; name: string; score: number; channel: string; channels?: string[] }>) ?? []).map(
              (c, i) => (
                <div className="obs-doc" key={`${c.dish_id}-${i}`}>
                  <span className="obs-doc-rank">{i + 1}</span>
                  <span className="obs-doc-name">{c.name || shortDish(c.dish_id)}</span>
                  <span className="obs-doc-channel">
                    {(c.channels?.length ? c.channels : [c.channel]).map(chanLabel).join(' · ')}
                  </span>
                  <em className="obs-doc-score">{typeof c.score === 'number' ? c.score.toFixed(3) : c.score}</em>
                </div>
              ),
            )}
          </div>
          {d.degraded ? <p className="obs-note">重排器不可用，本次按融合顺序返回。</p> : null}
        </div>
      )

    case 'dish_absent':
      return (
        <div className="obs-span-detail">
          <KV k="用户点名的菜" v={String(d.dish || '—')} />
          <KV k="对得上的候选" v={`${d.candidates ?? 0} 条都对不上`} />
          <p className="obs-note">
            库里没有这道菜的做法，同类菜不拿来顶替（避免答成另一道菜），直接转联网检索；联网也没有就明说查不到。
          </p>
        </div>
      )

    case 'pool':
      return (
        <div className="obs-span-detail">
          <KV k="类目" v={((d.categories as string[]) ?? []).join('、') || '—'} />
          <KV k="池内可选" v={`${d.pool_size ?? 0} 道`} />
          <KV k="取回" v={`${d.count ?? 0} 道`} />
          <p className="obs-note">
            语料里没有「硬菜」这个词，向量匹配不出来，于是直接按类目从库里挑菜，再交给相关性判定。
          </p>
        </div>
      )

    case 'critic_retrieval':
      return (
        <div className="obs-span-detail">
          <KV k="结论" v={d.sufficient ? '检索充分' : '检索不充分'} />
          <KV k="动作" v={String(d.action ?? '—')} />
          {((d.reasons as string[]) ?? []).length > 0 && (
            <div className="obs-kv">
              <span className="obs-kv-k">原因</span>
              <div className="obs-chip-row">
                {(d.reasons as string[]).map((r) => (
                  <span className="obs-tag" key={r}>{r}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      )

    case 'critic_answer':
      return (
        <div className="obs-span-detail">
          <KV k="结论" v={d.accepted ? '答案通过' : '答案未通过'} />
          <KV k="动作" v={String(d.action ?? '—')} />
          {((d.failed_checks as string[]) ?? []).length > 0 && (
            <div className="obs-kv">
              <span className="obs-kv-k">未通过项</span>
              <div className="obs-chip-row">
                {(d.failed_checks as string[]).map((r) => (
                  <span className="obs-tag" key={r}>{r}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      )

    case 'tool_call':
      return (
        <div className="obs-span-detail">
          <KV k="工具" v={String(d.tool ?? '—')} />
          <KV k="结果" v={d.ok ? '成功' : '失败'} />
        </div>
      )

    default:
      return null
  }
}

function KV({ k, v }: { k: string; v: string }) {
  return (
    <div className="obs-kv">
      <span className="obs-kv-k">{k}</span>
      <span className="obs-kv-v">{v}</span>
    </div>
  )
}

function TraceRaw({ trace }: { trace: Trace }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="obs-trace-raw">
      <button type="button" className="obs-more" onClick={() => setOpen((v) => !v)}>
        {open ? '收起原始事件' : '查看原始事件'}
      </button>
      {open && <pre className="obs-code obs-inline">{JSON.stringify(trace, null, 2)}</pre>}
    </div>
  )
}

function EmptyState({ hint }: { hint: string }) {
  return (
    <div className="obs-empty">
      <ActivityIcon width={26} height={26} />
      <p>{hint}</p>
    </div>
  )
}
