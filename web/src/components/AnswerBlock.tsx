import type { ChatMessage } from '../hooks/useChat'
import { parseAnswer } from '../lib/parseAnswer'
import type { Citation } from '../types'
import { WarningIcon } from './Icons'
import { InlineMarkdown } from './MarkdownView'

interface Props {
  message: ChatMessage
  onCitation: (dishId: string) => void
  /** 只有最后一条消息的追问选项可点，历史里的保留为静态展示 */
  interactive?: boolean
  onOption?: (value: string) => void
}

type Block =
  | { kind: 'p'; text: string }
  | { kind: 'h'; text: string }
  | { kind: 'ol'; items: string[] }
  | { kind: 'ul'; items: string[] }

/** 把模型输出的自然语言排成段落/列表，避免整段糊在一起。 */
function toBlocks(raw: string): Block[] {
  const blocks: Block[] = []
  let para: string[] = []
  let list: { type: 'ol' | 'ul'; items: string[] } | null = null

  const flushPara = () => {
    if (para.length) {
      blocks.push({ kind: 'p', text: para.join(' ') })
      para = []
    }
  }
  const flushList = () => {
    if (list) {
      blocks.push({ kind: list.type, items: list.items })
      list = null
    }
  }

  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t) {
      flushPara()
      flushList()
      continue
    }
    const h = t.match(/^#{1,4}\s*(.+)$/)
    if (h) {
      flushPara()
      flushList()
      blocks.push({ kind: 'h', text: h[1] })
      continue
    }
    const ol = t.match(/^(\d+)[.、)]\s*(.+)$/)
    if (ol) {
      flushPara()
      if (!list || list.type !== 'ol') {
        flushList()
        list = { type: 'ol', items: [] }
      }
      list.items.push(ol[2])
      continue
    }
    const ul = t.match(/^[-*•·]\s*(.+)$/)
    if (ul) {
      flushPara()
      if (!list || list.type !== 'ul') {
        flushList()
        list = { type: 'ul', items: [] }
      }
      list.items.push(ul[1])
      continue
    }
    flushList()
    para.push(t)
  }
  flushPara()
  flushList()
  return blocks
}

function Prose({ text, fromPath, onOpenDoc }: {
  text: string
  fromPath: string
  onOpenDoc?: (dishId: string) => void
}) {
  const blocks = toBlocks(text)
  const md = (t: string) => (
    <InlineMarkdown text={t} fromPath={fromPath} onOpenDoc={onOpenDoc} />
  )
  return (
    <div className="prose">
      {blocks.map((b, i) => {
        if (b.kind === 'p') return <p key={i}>{md(b.text)}</p>
        if (b.kind === 'h') return <h4 key={i} className="prose-h">{md(b.text)}</h4>
        if (b.kind === 'ol')
          return (
            <ol key={i} className="prose-ol">
              {b.items.map((it, j) => (
                <li key={j}>{md(it)}</li>
              ))}
            </ol>
          )
        return (
          <ul key={i} className="prose-ul">
            {b.items.map((it, j) => (
              <li key={j}>{md(it)}</li>
            ))}
          </ul>
        )
      })}
    </div>
  )
}

export function AnswerBlock({ message, onCitation, interactive, onOption }: Props) {
  if (message.pending && !message.text) {
    return (
      <div className="answer pending" role="status" aria-live="polite">
        <span className="thinking-dots" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
        <span className="pending-hint">{message.stage || '正在处理…'}</span>
      </div>
    )
  }

  if (message.error) {
    return (
      <div className="answer error" role="alert">
        <div className="error-head">
          <span className="error-code">{message.error.code}</span>
          <span className="error-msg">{message.error.message}</span>
        </div>
        {message.error.retryable && <p className="error-hint">可重新发送，或换个说法再问。</p>}
      </div>
    )
  }

  // 模板答案（【菜名】+ 用料/步骤）走结构化渲染；模型自由作答走段落渲染
  const structured =
    message.text.trimStart().startsWith('【') || /\n(用料|步骤|小贴士)：/.test(message.text)
  const p = structured ? parseAnswer(message.text) : null
  const kbCitations = message.citations.filter((c) => (c.source ?? 'kb') === 'kb')
  const webCitations = message.citations.filter((c) => c.source === 'web')
  // 图片/相对链接都以第一条知识库引用的原文路径为基准解析
  const fromPath = kbCitations[0]?.source_path ?? ''
  const md = (t: string) => (
    <InlineMarkdown text={t} fromPath={fromPath} onOpenDoc={onCitation} />
  )

  return (
    <div className="answer">
      {structured && p ? (
        <>
          {p.title && (
            <header className="dish-head">
              <h3 className="dish-title">{p.title}</h3>
              <button
                type="button"
                className="dish-link"
                onClick={() => onCitation(kbCitations[0]?.dish_id ?? '')}
                hidden={kbCitations.length === 0}
              >
                查看完整菜谱
              </button>
            </header>
          )}
          {p.intro.filter(Boolean).length > 0 && (
            <p className="answer-intro">{md(p.intro.filter(Boolean).join(' '))}</p>
          )}
          {p.meta.length > 0 && (
            <ul className="meta-row">
              {p.meta.map((m) => (
                <li key={m}>{m.replace(/^预估/, '')}</li>
              ))}
            </ul>
          )}
          {p.warning && (
            <p className="callout" role="note">
              <WarningIcon width={16} height={16} />
              <span>{md(p.warning)}</span>
            </p>
          )}
          {p.ingredients.length > 0 && (
            <section className="block">
              <h4 className="block-title">用料</h4>
              <dl className="ing-grid">
                {p.ingredients.map((ing, i) => (
                  <div className="ing-row" key={`${ing.name}-${i}`}>
                    <dt>{ing.name}</dt>
                    <dd>{ing.amount}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
          {p.steps.length > 0 && (
            <section className="block">
              <h4 className="block-title">步骤</h4>
              <ol className="step-list">
                {p.steps.map((s, i) => (
                  <li key={i}>
                    <span className="step-no" aria-hidden="true">
                      {i + 1}
                    </span>
                    <span>{md(s)}</span>
                  </li>
                ))}
              </ol>
            </section>
          )}
          {p.tips.length > 0 && (
            <section className="block">
              <h4 className="block-title">小贴士</h4>
              <ul className="tip-list">
                {p.tips.map((t, i) => (
                  <li key={i}>{md(t)}</li>
                ))}
              </ul>
            </section>
          )}
        </>
      ) : (
        <Prose text={message.text} fromPath={fromPath} onOpenDoc={onCitation} />
      )}

      {message.source === 'web' && (
        <p className="callout web-note" role="note">
          <WarningIcon width={16} height={16} />
          <span>以上内容来自网络检索，未经本地菜谱库校验，做法和用量请自行判断。</span>
        </p>
      )}

      {message.citations.length > 0 && (
        <footer className="cite-row">
          <span className="cite-label">参考</span>
          {kbCitations.map((c: Citation, i) => (
            <button
              type="button"
              key={`${c.dish_id}-${i}`}
              className="cite-chip"
              onClick={() => onCitation(c.dish_id)}
              title={c.source_path}
            >
              <span className="cite-index">{i + 1}</span>
              {c.display_name}
            </button>
          ))}
          {webCitations.map((c, i) => (
            <a
              key={`${c.url}-${i}`}
              className="cite-chip web"
              href={c.url ?? '#'}
              target="_blank"
              rel="noreferrer noopener"
              title={c.url ?? ''}
            >
              <span className="cite-index">网</span>
              {c.display_name || c.source_path}
            </a>
          ))}
        </footer>
      )}

      {message.clarify && interactive && (
        <div className="clarify-row">
          <span className="clarify-hint">选一个方向，我接着帮你挑：</span>
          {message.clarify.options.map((o) => (
            <button
              type="button"
              key={o.value}
              className="clarify-chip"
              onClick={() => onOption?.(o.value)}
            >
              {o.label}
            </button>
          ))}
        </div>
      )}

      {message.hint && interactive && (
        <div className="clarify-row">
          <button
            type="button"
            className="clarify-chip"
            onClick={() => onOption?.(`为什么先推荐${message.hint!.dish}`)}
          >
            {message.hint.text}
          </button>
        </div>
      )}

      {message.degraded && (
        <p className="degraded-note">
          <WarningIcon width={14} height={14} />
          本次回答在降级模式下生成，部分能力（如关键词检索）暂不可用。
        </p>
      )}
    </div>
  )
}
