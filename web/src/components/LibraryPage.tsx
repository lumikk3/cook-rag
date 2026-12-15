import { useCallback, useEffect, useMemo, useState } from 'react'
import { getLibrary, getLibraryDoc } from '../api'
import type { LibraryDoc, LibraryIndex, LibraryItem } from '../types'
import { ArrowLeftIcon, BowlIcon, CloseIcon, SearchIcon } from './Icons'
import { PageDecor } from './Decor'
import { MarkdownView } from './MarkdownView'

interface Props {
  onBack: () => void
  /** 「问这道菜」：回到对话并直接发问 */
  onAsk?: (text: string) => void
}

const DIFF = (n: number | null) => (n ? '★'.repeat(Math.min(5, Math.max(1, n))) : '—')

export function LibraryPage({ onBack, onAsk }: Props) {
  const [index, setIndex] = useState<LibraryIndex | null>(null)
  const [loading, setLoading] = useState(true)
  const [active, setActive] = useState<string>('all')
  const [query, setQuery] = useState('')
  const [doc, setDoc] = useState<LibraryDoc | null>(null)
  const [docLoading, setDocLoading] = useState(false)
  const [docError, setDocError] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    void (async () => {
      const data = await getLibrary()
      if (!alive) return
      setIndex(data)
      setLoading(false)
    })()
    return () => {
      alive = false
    }
  }, [])

  const knownIds = useMemo(() => {
    const set = new Set<string>()
    for (const g of index?.groups ?? []) for (const it of g.items) set.add(it.dish_id)
    return set
  }, [index])

  const labels = index?.category_labels ?? {}
  const tipsSub = index?.tips_sub_labels ?? {}

  const openDoc = useCallback(async (dishId: string) => {
    setDocLoading(true)
    setDocError(null)
    setDoc(null)
    const data = await getLibraryDoc(dishId)
    if (!data) {
      setDocError(`读不到「${dishId}」的原文，可能文件已不在语料目录里。`)
      setDocLoading(false)
      return
    }
    setDoc(data)
    setDocLoading(false)
  }, [])

  useEffect(() => {
    if (!doc && !docError) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDoc(null)
        setDocError(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [doc, docError])

  // 深链：#/library/<dish_id> 直接打开某条原文（刷新/分享不丢内容）
  useEffect(() => {
    const rest = window.location.hash.replace('#/library', '').replace(/^\//, '')
    if (!rest) return
    try {
      void openDoc(decodeURIComponent(rest))
    } catch {
      /* 非法编码忽略 */
    }
  }, [openDoc])

  const q = query.trim().toLowerCase()
  const searching = q.length > 0

  const flat = useMemo(() => {
    if (!index) return [] as { item: LibraryItem; group: string }[]
    const all = index.groups.flatMap((g) => g.items.map((it) => ({ item: it, group: g.label })))
    if (!searching) {
      return active === 'all'
        ? all
        : all.filter(({ item }) => item.category === active)
    }
    return all.filter(
      ({ item }) =>
        item.name.toLowerCase().includes(q) ||
        item.dish_id.toLowerCase().includes(q) ||
        item.intro.toLowerCase().includes(q),
    )
  }, [index, active, q, searching])

  const metaOf = (it: LibraryItem) =>
    [
      it.time_minutes ? `${it.time_minutes} 分钟` : null,
      it.kind === 'dish' ? `难度 ${DIFF(it.difficulty)}` : tipsSub[it.tips_sub ?? ''] ?? '知识',
    ]
      .filter(Boolean)
      .join(' · ')

  return (
    <div className="lib-page">
      <PageDecor variant="library" />
      <header className="lib-top">
        <button type="button" className="icon-btn" onClick={onBack} aria-label="返回对话">
          <ArrowLeftIcon />
        </button>
        <span className="lib-mark" aria-hidden="true">
          <BowlIcon width={18} height={18} />
        </span>
        <div className="lib-title">
          <strong>菜谱库目录</strong>
          <span>
            知识库原文 · 共 {index?.total ?? '—'} 条
            {index ? `（菜谱 ${index.dish_count} · 技巧 ${index.tips_count}）` : ''}
          </span>
        </div>
        <label className="lib-search">
          <SearchIcon width={16} height={16} />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜菜名、食材或关键词"
            spellCheck={false}
            aria-label="搜索知识库"
          />
          {searching && (
            <button type="button" className="lib-search-clear" onClick={() => setQuery('')} aria-label="清空搜索">
              <CloseIcon width={13} height={13} />
            </button>
          )}
        </label>
      </header>

      <div className="lib-body">
        <nav className="lib-rail" aria-label="菜谱分类">
          <button
            type="button"
            className={active === 'all' && !searching ? 'lib-cat on' : 'lib-cat'}
            onClick={() => {
              setActive('all')
              setQuery('')
            }}
          >
            <span>全部</span>
            <em>{index?.total ?? ''}</em>
          </button>
          {(index?.groups ?? []).map((g) => (
            <button
              type="button"
              key={g.key}
              className={active === g.key && !searching ? 'lib-cat on' : 'lib-cat'}
              onClick={() => {
                setActive(g.key)
                setQuery('')
              }}
            >
              <span>{g.label}</span>
              <em>{g.count}</em>
            </button>
          ))}
          {loading && <p className="lib-rail-hint">读取目录…</p>}
          {!loading && !index && <p className="lib-rail-hint">目录读取失败，检查后端是否在跑。</p>}
        </nav>

        <main className="lib-main">
          <div className="lib-main-head">
            <span className="lib-count">
              {searching ? `「${query.trim()}」命中 ${flat.length} 条` : `${flat.length} 条`}
            </span>
            <span className="lib-hint">点击任意一条，直接看知识库里的原始 Markdown</span>
          </div>

          <div className="lib-grid">
            {flat.map(({ item }) => (
              <button
                type="button"
                key={item.dish_id}
                className="lib-card"
                onClick={() => void openDoc(item.dish_id)}
                title={item.dish_id}
              >
                <span className="lib-card-name">{item.name}</span>
                {item.intro && <span className="lib-card-intro">{item.intro}</span>}
                <span className="lib-card-foot">
                  <span className="lib-tag">{labels[item.category] ?? item.category}</span>
                  <span className="lib-card-meta">{metaOf(item)}</span>
                </span>
              </button>
            ))}
          </div>

          {!loading && flat.length === 0 && (
            <p className="lib-empty">
              {searching ? '没有匹配的条目，换个关键词试试（比如「茄子」「油温」）。' : '这个分类下暂时没有内容。'}
            </p>
          )}
        </main>
      </div>

      {(doc || docLoading || docError) && (
        <div
          className="lib-modal-scrim"
          onClick={() => {
            setDoc(null)
            setDocError(null)
          }}
          role="presentation"
        >
          <div
            className="lib-modal"
            role="dialog"
            aria-modal="true"
            aria-label={doc?.name ?? '知识库原文'}
            onClick={(e) => e.stopPropagation()}
          >
            <header className="lib-modal-top">
              <div className="lib-modal-title">
                <h2>{doc?.name ?? '读取中…'}</h2>
                <span className="lib-modal-path">
                  {doc ? doc.source_path : '知识库原件'}
                  {doc?.exists === false && <em className="lib-miss"> · 原件缺失</em>}
                </span>
              </div>
              <div className="lib-modal-actions">
                {doc && onAsk && doc.kind === 'dish' && (
                  <button
                    type="button"
                    className="lib-ask-btn"
                    onClick={() => {
                      setDoc(null)
                      onAsk(`${doc.name}怎么做`)
                    }}
                  >
                    问这道菜
                  </button>
                )}
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => {
                    setDoc(null)
                    setDocError(null)
                  }}
                  aria-label="关闭"
                >
                  <CloseIcon />
                </button>
              </div>
            </header>

            <div className="lib-modal-body">
              {docLoading && <p className="lib-empty">正在读取原文…</p>}
              {docError && <p className="lib-empty">{docError}</p>}
              {doc && doc.markdown && (
                <MarkdownView
                  source={doc.markdown}
                  fromPath={doc.source_path}
                  onOpenDoc={(id) => void openDoc(id)}
                  knownIds={knownIds}
                />
              )}
              {doc && !doc.markdown && (
                <div className="lib-empty">
                  <p>这条的知识库原件不在语料目录里（{doc.source_path}），但索引还在。</p>
                  <p>
                    结构化摘要：用时 {doc.meta.time_minutes ?? '未标注'} 分钟 · 难度{' '}
                    {doc.meta.difficulty ?? '未标注'} · 用料 {doc.meta.ingredient_count} 项 · 步骤{' '}
                    {doc.meta.step_count} 步。
                  </p>
                </div>
              )}
            </div>

            {doc && (
              <footer className="lib-modal-foot">
                <span>知识库原始文件，正文未经模型改写</span>
                <span className="mono">{doc.chars} 字符</span>
              </footer>
            )}
          </div>
        </div>
      )}
    </div>
  )
}