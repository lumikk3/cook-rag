import { useEffect, useRef, useState } from 'react'
import { searchDishes } from '../api'
import type { AdminInfo, DishBrief, Readyz } from '../types'
import type { Session } from '../sessions/store'
import type { User } from '../lib/auth'
import {
  ActivityIcon,
  BowlIcon,
  ChatIcon,
  ChevronDownIcon,
  CloseIcon,
  DiceIcon,
  HeartIcon,
  PlusIcon,
  SearchIcon,
  TrashIcon,
} from './Icons'
import './sidebar.css'

interface Props {
  sessions: Session[]
  sessionId: string
  runningIds?: string[]
  info: AdminInfo | null
  ready: Readyz | null
  user?: User | null
  onLogout?: () => void
  onPickDish: (dishId: string) => void
  onNewSession: () => void
  onSelectSession: (id: string) => void
  onDeleteSession: (id: string) => void
  onOpenTrace: () => void
  onOpenTaste: () => void
  /** 打开「今天吃什么」随机推荐玩法 */
  onOpenSpin?: () => void
  /** 打开知识库完整目录页 */
  onOpenLibrary: () => void
  onClose?: () => void
}

const PROBE_LABEL: Record<string, string> = {
  milvus: '向量库',
  elasticsearch: '关键词',
  neo4j: '知识图谱',
  redis: '会话缓存',
  postgres: '业务库',
  llm: '大模型',
}

const DAY = 86400000

function groupLabel(ts: number): string {
  const now = new Date()
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  if (ts >= todayStart) return '今天'
  if (ts >= todayStart - DAY) return '昨天'
  if (ts >= todayStart - 6 * DAY) return '7 天内'
  return '更早'
}

export function Sidebar({
  sessions,
  sessionId,
  runningIds = [],
  info,
  ready,
  user,
  onLogout,
  onPickDish,
  onNewSession,
  onSelectSession,
  onDeleteSession,
  onOpenTrace,
  onOpenTaste,
  onOpenSpin,
  onOpenLibrary,
  onClose,
}: Props) {
  const [q, setQ] = useState('')
  const [items, setItems] = useState<DishBrief[]>([])
  const [loading, setLoading] = useState(false)
  const [dishesOpen, setDishesOpen] = useState(false)
  const [statusOpen, setStatusOpen] = useState(false)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => {
    window.clearTimeout(timer.current)
    if (!q.trim()) {
      setItems([])
      setLoading(false)
      return
    }
    setLoading(true)
    timer.current = window.setTimeout(async () => {
      try {
        const list = await searchDishes(q)
        setItems(list)
      } catch {
        setItems([])
      } finally {
        setLoading(false)
      }
    }, 260)
    return () => window.clearTimeout(timer.current)
  }, [q])

  const sorted = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt)
  const groups: { label: string; items: Session[] }[] = []
  for (const s of sorted) {
    const label = groupLabel(s.updatedAt)
    const g = groups.find((x) => x.label === label)
    if (g) g.items.push(s)
    else groups.push({ label, items: [s] })
  }

  const probes = ready ? Object.entries(ready.checks) : []
  const okCount = probes.filter(([, v]) => v.ok).length
  const allOk = probes.length > 0 && okCount === probes.length

  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true">
          <BowlIcon width={20} height={20} />
        </span>
        <div className="brand-text">
          <strong>尝尝咸淡</strong>
          <span>菜谱问答 · HowToCook</span>
        </div>
        {onClose && (
          <button type="button" className="icon-btn sidebar-close" onClick={onClose} aria-label="关闭侧栏">
            <CloseIcon />
          </button>
        )}
      </div>

      <button type="button" className="new-chat-btn" onClick={onNewSession}>
        <PlusIcon width={15} height={15} />
        <span>新对话</span>
      </button>

      <section className="history-section">
        <div className="side-head">
          <span className="side-label">历史会话</span>
          <span className="side-count">{sessions.length}</span>
        </div>
        <ul className="history-list">
          {groups.map((g) => (
            <li className="history-group" key={g.label}>
              <div className="history-group-label">{g.label}</div>
              <ul>
                {g.items.map((s) => (
                  <li
                    key={s.id}
                    className={s.id === sessionId ? 'history-item active' : 'history-item'}
                  >
                    <button
                      type="button"
                      className="history-main"
                      onClick={() => onSelectSession(s.id)}
                      title={s.id}
                    >
                      {runningIds.includes(s.id) ? (
                        <span className="gen-dot" aria-label="生成中" title="生成中" />
                      ) : (
                        <ChatIcon width={14} height={14} className="history-icon" />
                      )}
                      <span className="history-text">
                        <span className="history-title">{s.title}</span>
                        <span className="history-no">{s.id}</span>
                      </span>
                    </button>
                    <button
                      type="button"
                      className="history-del"
                      onClick={() => onDeleteSession(s.id)}
                      aria-label="删除会话"
                      title="删除会话"
                    >
                      <TrashIcon width={13} height={13} />
                    </button>
                  </li>
                ))}
              </ul>
            </li>
          ))}
          {sorted.length === 0 && <li className="dish-empty">暂无历史会话</li>}
        </ul>
      </section>

      <section className="side-bottom">
        <nav className="side-nav" aria-label="功能入口">
          <button type="button" className="trace-nav-btn play-entry" onClick={onOpenSpin}>
            <DiceIcon width={15} height={15} />
            <span>今天吃什么？</span>
            <span className="nav-new">玩</span>
          </button>
          <button type="button" className="trace-nav-btn" onClick={onOpenTaste}>
            <HeartIcon width={14} height={14} />
            <span>我的口味</span>
          </button>
          <button type="button" className="trace-nav-btn" onClick={onOpenTrace}>
            <ActivityIcon width={14} height={14} />
            <span>链路与审计日志</span>
          </button>
        </nav>

        <div className={dishesOpen ? 'fold-block open' : 'fold-block'}>
          <button
            type="button"
            className="fold-head"
            onClick={() => setDishesOpen((v) => !v)}
            aria-expanded={dishesOpen}
          >
            <span>菜谱库</span>
            {info && <em>{info.recipe_count} 道</em>}
            <ChevronDownIcon width={12} height={12} className={dishesOpen ? 'rot' : ''} />
          </button>
          <button type="button" className="fold-entry" onClick={onOpenLibrary} title="打开目录 · 看知识库原文">
            完整目录
            <span aria-hidden="true">→</span>
          </button>
          {dishesOpen && (
            <div className="fold-body">
              <label className="search-box">
                <SearchIcon width={14} height={14} />
                <input
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  placeholder="搜菜名，如 红烧肉"
                  aria-label="搜索菜谱"
                  spellCheck={false}
                />
                {loading && <span className="spinner" aria-hidden="true" />}
              </label>
              <ul className="dish-results">
                {items.map((d) => (
                  <li key={d.dish_id}>
                    <button type="button" onClick={() => onPickDish(d.dish_id)} title={d.dish_id}>
                      <span className="dish-name">{d.name}</span>
                      <span className="dish-cat">{d.category[0] ?? ''}</span>
                    </button>
                  </li>
                ))}
                {!loading && q.trim() !== '' && items.length === 0 && (
                  <li className="dish-empty">没有匹配的菜名</li>
                )}
              </ul>
            </div>
          )}
        </div>

        <div className={statusOpen ? 'fold-block open' : 'fold-block'}>
          <button
            type="button"
            className="fold-head"
            onClick={() => setStatusOpen((v) => !v)}
            aria-expanded={statusOpen}
          >
            <span
              className={probes.length ? (allOk ? 'status-dot ok' : 'status-dot bad') : 'status-dot idle'}
              aria-hidden="true"
            />
            <span>服务状态</span>
            <em className={allOk ? 'all-ok' : ''}>
              {probes.length ? `${okCount}/${probes.length}` : '—'}
            </em>
            <ChevronDownIcon width={12} height={12} className={statusOpen ? 'rot' : ''} />
          </button>
          {statusOpen && (
            <div className="fold-body">
              <ul className="probe-list">
                {probes.map(([name, v]) => (
                  <li key={name} className={v.ok ? 'ok' : 'bad'}>
                    <i aria-hidden="true" />
                    <span>{PROBE_LABEL[name] ?? name}</span>
                    <em>{v.ok ? (v.latency_ms != null ? `${v.latency_ms}ms` : 'ok') : (v.mode ?? 'down')}</em>
                  </li>
                ))}
                {probes.length === 0 && <li className="dish-empty">未连接后端</li>}
              </ul>
              {info && (
                <p className="embed-line" title={info.embed.model}>
                  嵌入 {info.embed.model} · {info.embed.dim}d
                  {info.offline_mode && <span className="tag">离线</span>}
                </p>
              )}
            </div>
          )}
        </div>
      </section>

      {user && (
        <div className="side-user">
          <span className="avatar" aria-hidden="true">
            {(user.display_name || user.username).slice(0, 1).toUpperCase()}
          </span>
          <div className="u-main">
            <div className="u-name">{user.display_name || user.username}</div>
            <div className="u-sub">@{user.username}</div>
          </div>
          {onLogout && (
            <button type="button" className="u-out" onClick={onLogout} title="退出登录">
              退出
            </button>
          )}
        </div>
      )}
    </aside>
  )
}