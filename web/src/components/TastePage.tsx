import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  addManualTaste,
  consolidateTaste,
  decideTaste,
  deleteTasteItem,
  forgetTaste,
  getTasteZones,
} from '../api'
import { ArrowLeftIcon, PlusIcon, SparkIcon, TrashIcon } from './Icons'
import { character } from '../lib/assets'
import type { ProfileItem, TasteZone } from '../types'
import './taste-duo.css'

const KINDS: { key: string; label: string; emoji: string; hint: string }[] = [
  { key: 'dislike', label: '不吃', emoji: '🚫', hint: '检索时直接排除，回答里也会提醒避开' },
  { key: 'allergy', label: '过敏', emoji: '⚠️', hint: '最高优先级，任何推荐都会避开' },
  { key: 'like', label: '喜欢', emoji: '💛', hint: '提高相关菜的排序倾向' },
  { key: 'diet', label: '饮食约束', emoji: '🥗', hint: '减脂、低盐、素食这类长期方向' },
  { key: 'cuisine', label: '偏好菜系', emoji: '🍜', hint: '川菜、粤菜、家常这类口味倾向' },
]

const KIND_ORDER = ['allergy', 'dislike', 'diet', 'like', 'cuisine']
const kindMeta = (k: string) => KINDS.find((x) => x.key === k) ?? { key: k, label: k, emoji: '•', hint: '' }
const pct = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 100)

function sourceText(item: ProfileItem): string {
  // 以 origin 为准：同样是「香菜」，手填的和猜出来的不能显示成同一个来源
  if (item.origin === 'manual' || item.source === 'manual') return '你亲手写的'
  if (item.source === 'consolidate' || item.source?.startsWith('llm')) return '从多个会话里归纳'
  if (item.source && item.source.startsWith('web-')) return `会话 ${item.source.replace('web-', '')} 里提到的`
  return item.source ? `来自 ${item.source}` : '对话里推断的'
}

export function TastePage({ onBack }: { onBack: () => void }) {
  const [zone, setZone] = useState<TasteZone | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [busy, setBusy] = useState(false)
  const [kind, setKind] = useState('dislike')
  const [value, setValue] = useState('')
  const [toast, setToast] = useState('')

  const reload = useCallback(async () => {
    setZone(await getTasteZones())
    setLoaded(true)
  }, [])

  useEffect(() => {
    void reload()
  }, [reload])

  const manual = zone?.manual ?? []
  const inferred = zone?.inferred ?? []
  const pending = useMemo(
    () => inferred.filter((i) => (i.status ?? 'pending') === 'pending'),
    [inferred],
  )
  const accepted = useMemo(
    () => inferred.filter((i) => i.status === 'active'),
    [inferred],
  )
  // 否掉 / 叫停的条目只作为记录存在，不再占「待你确认」的位置
  // 才不是=这条判断错了（可撤回）；别再提=这个词以后别再出现（不可撤回）
  const rejected = useMemo(
    () => inferred.filter((i) => i.status === 'rejected'),
    [inferred],
  )
  const muted = useMemo(
    () => inferred.filter((i) => i.status === 'muted'),
    [inferred],
  )
  // 叫停之后又被提到够多次：给一张确认卡，不自动恢复
  const unban = zone?.unban_suggestions ?? []

  const grouped = KIND_ORDER.map((k) => ({
    kind: k,
    meta: kindMeta(k),
    items: manual.filter((i) => i.kind === k),
  })).filter((g) => g.items.length > 0)

  const submit = async () => {
    const v = value.trim()
    if (!v) return
    setValue('')
    setZone(await addManualTaste(kind, v))
  }

  const runConsolidate = async () => {
    setBusy(true)
    try {
      const res = await consolidateTaste()
      setZone(res.zone)
      setToast(res.skipped || `新猜出 ${res.created} 条，来确认一下对不对`)
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (!toast) return
    const t = window.setTimeout(() => setToast(''), 4200)
    return () => window.clearTimeout(t)
  }, [toast])

  return (
    <div className="taste-page duo-page">
      <header className="taste-top">
        <button type="button" className="icon-btn" onClick={onBack} aria-label="返回对话">
          <ArrowLeftIcon />
        </button>
        <div className="taste-head-text">
          <h1>我的口味</h1>
          <p>
            两张纸条：左边是你自己写下来的规矩，右边是我从对话里猜的。猜的不算数，你点头才算。
          </p>
        </div>
        <div className="duo-stats" aria-label="口味记忆概览">
          <div className="duo-stat manual">
            <b>{manual.length}</b>
            <span>我说了才算</span>
          </div>
          <div className="duo-stat pending">
            <b>{pending.length}</b>
            <span>待你确认</span>
          </div>
          <div className="duo-stat accepted">
            <b>{accepted.length}</b>
            <span>已采信</span>
          </div>
        </div>
      </header>

      <div className="duo-grid">
        <aside className="duo-rail">
          <h3>记忆怎么用</h3>
          <ul className="duo-rail-list">
            {KINDS.map((k) => (
              <li key={k.key}>
                <span className="duo-rail-emoji" aria-hidden="true">
                  {k.emoji}
                </span>
                <div>
                  <b>{k.label}</b>
                  <small>{k.hint}</small>
                </div>
              </li>
            ))}
          </ul>
          <div className="duo-rail-chef">
            <img src={character('note.png')} alt="" />
            <p>写下来的规矩比猜出来的话更管用，右边那些猜的先放着也行。</p>
          </div>
        </aside>
        {/* ---------------- 我说了才算 ---------------- */}
        <section className="duo-panel duo-manual">
          <header className="duo-head">
            <div>
              <h2>
                我说了才算
                <span className="duo-tag">长期记忆</span>
              </h2>
              <p>你亲手加的条目，每条都直接进检索：忌口和过敏会被排除，喜欢的会被加权。</p>
            </div>
            <span className="duo-count">{manual.length}</span>
          </header>

          <div className="duo-add">
            <div className="duo-kinds">
              {KINDS.map((k) => (
                <button
                  type="button"
                  key={k.key}
                  className={kind === k.key ? 'duo-kind active' : 'duo-kind'}
                  onClick={() => setKind(k.key)}
                  title={k.hint}
                >
                  <span aria-hidden="true">{k.emoji}</span>
                  {k.label}
                </button>
              ))}
            </div>
            <div className="duo-input-row">
              <input
                value={value}
                onChange={(e) => setValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void submit()
                }}
                placeholder={
                  kind === 'diet' ? '例如：减脂、少油少盐' : kind === 'allergy' ? '例如：花生、虾' : '例如：香菜、内脏'
                }
                maxLength={20}
                aria-label="新增口味条目"
              />
              <button type="button" className="duo-add-btn" onClick={submit} disabled={!value.trim()}>
                <PlusIcon width={15} height={15} />
                记下
              </button>
            </div>
            <p className="duo-hint">{kindMeta(kind).hint}</p>
          </div>

          <div className="duo-body">
            {!loaded && <p className="duo-empty">读取中…</p>}
            {loaded && grouped.length === 0 && (
              <p className="duo-empty">
                还是一片空白。写一条「不吃香菜」试试，下一轮回答就会自动避开它。
              </p>
            )}
            {grouped.map((g) => (
              <div className="duo-group" key={g.kind}>
                <div className="duo-group-title">
                  <span aria-hidden="true">{g.meta.emoji}</span>
                  {g.meta.label}
                  <em>{g.items.length}</em>
                </div>
                <ul className="duo-chips">
                  {g.items.map((it) => (
                    <li key={it.id} className={`duo-chip ${g.kind}`}>
                      <span className="duo-chip-text">{it.value}</span>
                      <button
                        type="button"
                        onClick={async () => setZone(await deleteTasteItem(it.id))}
                        aria-label={`删掉 ${it.value}`}
                        title="删掉这条"
                      >
                        <TrashIcon width={12} height={12} />
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>

          <footer className="duo-foot">
            <span>共 {manual.length} 条 · 只有你能改</span>
            <button
              type="button"
              className="duo-ghost"
              onClick={async () => {
                if (!window.confirm('清空「我说了才算」里的所有条目？猜的部分不受影响。')) return
                setZone(await forgetTaste('manual'))
              }}
              disabled={manual.length === 0}
            >
              全部清空
            </button>
          </footer>
        </section>

        {/* ---------------- 猜猜是什么 ---------------- */}
        <section className="duo-panel duo-guess">
          <header className="duo-head">
            <div>
              <h2>
                猜猜是什么
                <span className="duo-tag soft">短期 → 长期</span>
              </h2>
              <p>我从你们聊过的话里归纳出来的。标了「待确认」的只做软提醒，不会真的过滤菜谱。</p>
            </div>
            <span className="duo-count">{pending.length + accepted.length}</span>
          </header>

          <div className="duo-guess-bar">
            <button type="button" className="duo-add-btn soft" onClick={runConsolidate} disabled={busy}>
              <SparkIcon width={15} height={15} />
              {busy ? '正在翻旧对话…' : '再猜一次'}
            </button>
            <span className="duo-guess-note">读最近几个会话里你的原话，不读我的回答</span>
          </div>

          {toast && <p className="duo-toast">{toast}</p>}

          <div className="duo-body">
            {!loaded && <p className="duo-empty">读取中…</p>}
            {loaded && pending.length + accepted.length + rejected.length + muted.length === 0 && (
              <p className="duo-empty">
                还没有可猜的东西。先在对话里聊几顿想吃的，再回来点「再猜一次」。
              </p>
            )}

            {unban.length > 0 && (
              <div className="duo-unban">
                {unban.map((it) => (
                  <div className="duo-unban-card" key={it.id}>
                    <p>
                      你叫停过「{it.value}」，最近又提到 {it.mute_hits ?? 2} 次。要解除吗？
                    </p>
                    <div className="duo-unban-actions">
                      <button
                        type="button"
                        className="duo-yes"
                        onClick={async () => setZone(await decideTaste(it.id, 'unban'))}
                        title="解除叫停，并按「喜欢」记住它"
                      >
                        解除并记住
                      </button>
                      <button
                        type="button"
                        className="duo-mute"
                        onClick={async () => setZone(await decideTaste(it.id, 'dismiss_unban'))}
                        title="只这一顿想吃，长期记忆不动，叫停继续有效"
                      >
                        只是这次想吃
                      </button>
                      <button
                        type="button"
                        className="duo-ghost"
                        onClick={async () => setZone(await decideTaste(it.id, 'keep_mute'))}
                        title="继续叫停，并把到期时间再顺延 90 天"
                      >
                        继续叫停
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {pending.length > 0 && (
              <>
                <div className="duo-group-title">
                  待你确认
                  <em>{pending.length}</em>
                </div>
                <ul className="duo-guess-list">
                  {pending.map((it) => (
                    <li key={it.id} className="duo-guess-card">
                      <div className="duo-guess-top">
                        <span className={`duo-mini ${it.kind}`}>
                          {kindMeta(it.kind).emoji} {kindMeta(it.kind).label}
                        </span>
                        <span className="duo-conf">把握 {pct(it.confidence)}%</span>
                      </div>
                      <div className="duo-guess-value">{it.value}</div>
                      {it.evidence && it.evidence !== '用户手动填写' && (
                        <blockquote className="duo-evidence">「{it.evidence.slice(0, 48)}」</blockquote>
                      )}
                      <div className="duo-guess-meta">
                        {sourceText(it)}
                        {it.hits > 1 ? ` · 提到 ${it.hits} 次` : ''}
                      </div>
                      <div className="duo-guess-actions">
                        <button
                          type="button"
                          className="duo-yes"
                          onClick={async () => setZone(await decideTaste(it.id, 'accept'))}
                        >
                          猜对了
                        </button>
                        <button
                          type="button"
                          className="duo-no"
                          onClick={async () => setZone(await decideTaste(it.id, 'reject'))}
                          title="这条猜错了；以后你换了说法再提到，它会重新来问"
                        >
                          才不是
                        </button>
                        <button
                          type="button"
                          className="duo-mute"
                          onClick={async () => setZone(await decideTaste(it.id, 'mute'))}
                          title="这个词以后别再提：猜测和开放推荐都避开，90 天后自动解除（手填照常生效）"
                        >
                          别再提
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              </>
            )}

            {accepted.length > 0 && (
              <>
                <div className="duo-group-title">
                  已经采信
                  <em>{accepted.length}</em>
                </div>
                <ul className="duo-chips">
                  {accepted.map((it) => (
                    <li key={it.id} className={`duo-chip ${it.kind} accepted`}>
                      <span className="duo-chip-text">{it.value}</span>
                      <button
                        type="button"
                        onClick={async () => setZone(await decideTaste(it.id, 'revive'))}
                        aria-label={`撤回 ${it.value}`}
                        title="改主意了，退回待确认"
                      >
                        <ArrowLeftIcon width={12} height={12} />
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}

            {rejected.length > 0 && (
              <>
                <div className="duo-group-title">
                  已否掉
                  <em>{rejected.length}</em>
                </div>
                <ul className="duo-chips">
                  {rejected.map((it) => (
                    <li key={it.id} className={`duo-chip ${it.kind} rejected`}>
                      <span className="duo-chip-text">{it.value}</span>
                      <button
                        type="button"
                        onClick={async () => setZone(await decideTaste(it.id, 'revive'))}
                        aria-label={`把 ${it.value} 放回待确认`}
                        title="撤回：放回待确认，下次换说法还会重新猜"
                      >
                        <ArrowLeftIcon width={12} height={12} />
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}

            {muted.length > 0 && (
              <>
                <div className="duo-group-title">
                  已叫停
                  <em>{muted.length}</em>
                </div>
                <ul className="duo-chips">
                  {muted.map((it) => (
                    <li key={it.id} className={`duo-chip ${it.kind} muted`}>
                      <span className="duo-chip-text">{it.value}</span>
                    </li>
                  ))}
                </ul>
                <p className="duo-guess-dismissed">
                  叫停的词不再进猜测，也不在开放推荐里出现；点名菜、搜菜谱不受影响。90 天后自动解除。
                </p>
              </>
            )}

            {pending.length === 0 && accepted.length === 0
              && rejected.length + muted.length > 0 && (
              <p className="duo-empty">
                猜过的条目都被你否掉或叫停了。换点新话题，我再试着猜。
              </p>
            )}
          </div>

          <footer className="duo-foot">
            <span>猜错不影响做饭：没确认的条目不会过滤任何菜</span>
            <button
              type="button"
              className="duo-ghost"
              onClick={async () => {
                if (!window.confirm('清空所有系统猜出来的条目？')) return
                setZone(await forgetTaste('inferred'))
              }}
              disabled={inferred.length === 0}
            >
              清空猜测
            </button>
          </footer>
        </section>
      </div>

      <p className="duo-legal">
        记忆规则：同一条被反复提到会提高置信度，手动添加默认 80%；超过 120 天没再提到、且你一直没确认的猜测会自动过期。
        账号编号 {zone?.uid ?? '—'}，数据只在你自己的目录里。
      </p>
    </div>
  )
}