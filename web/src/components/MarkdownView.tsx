import { useState } from 'react'
import type { ReactNode } from 'react'
import { parseMarkdown, resolveDocLink } from '../lib/markdown'
import type { MdBlock } from '../lib/markdown'
import { imageUrlFor } from '../lib/media'
import './dish-media.css'

interface Props {
  source: string
  /** 当前文档的相对路径，用于把 .md 相对链接解析成知识库条目 */
  fromPath: string
  /** 命中知识库里的条目时回调（跳转另一篇原文） */
  onOpenDoc?: (dishId: string) => void
  /** 已知条目集合，用来判断链接是否可跳 */
  knownIds?: Set<string>
}

const INLINE = /(!\[[^\]]*\]\([^)\s]+\)|\*\*[^*]+\*\*|`[^`]+`|\[[^\]]*\]\([^)\s]+\)|<https?:\/\/[^>\s]+>|\*[^*]+\*)/g

/** 语料配图：解析不出来或加载失败就悄悄不渲染，不留下坏图标占位 */
function MdImage({ url, alt, block = false }: { url: string; alt: string; block?: boolean }) {
  const [failed, setFailed] = useState(false)
  if (failed) return null
  return (
    <span className={`md-figure ${block ? 'block' : 'inline'}`}>
      <img src={url} alt={alt} loading="lazy" decoding="async" onError={() => setFailed(true)} />
      {alt && <span className="md-figure-cap">{alt}</span>}
    </span>
  )
}

/**
 * 原文结尾的那句「如果您遵循本指南……请提出 Issue 或 Pull request」是语料自带的模板话术，
 * 读者看到不知道去哪儿提、也看不出这家常菜谱来自哪个项目。这里替换成带仓库链接的说法。
 * 只换这一句，正文一个字不动。
 */
const UPSTREAM = 'https://github.com/Anduin2017/HowToCook'
const OUR_FOOTER =
  `这道菜的做法来自开源菜谱项目 [HowToCook](${UPSTREAM})。` +
  `照着做下来发现分量不对、步骤有坑，或者你有更地道的做法，欢迎去项目里提 ` +
  `[Issue](${UPSTREAM}/issues) 或 [Pull Request](${UPSTREAM}/pulls)，让下一版菜谱更准。`

const UPSTREAM_FOOTER = [
  // 语料里的完整句式，容忍全角/半角标点与多余空格
  /如果您(?:遵循|按照)本指南[^。\n]*?请(?:提出|提交)\s*Issue\s*或\s*Pull\s*request\s*[。.]?/gi,
  // 个别文档只留了后半句
  /请(?:提出|提交)\s*Issue\s*或\s*Pull\s*request\s*[。.]?/gi,
]

function normalizeSource(src: string): string {
  let out = src
  for (const re of UPSTREAM_FOOTER) out = out.replace(re, OUR_FOOTER)
  return out
}

function inline(text: string, props: Props): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  let key = 0
  for (const m of text.matchAll(INLINE)) {
    const idx = m.index ?? 0
    if (idx > last) out.push(text.slice(last, idx))
    const token = m[0]

    if (token.startsWith('![')) {
      const img = token.match(/^!\[([^\]]*)\]\(([^)\s]+)\)$/)
      if (img) {
        const url = imageUrlFor(props.fromPath, img[2])
        if (url) out.push(<MdImage key={key++} url={url} alt={img[1].trim()} />)
        else out.push(img[1].trim())
      } else {
        out.push(token)
      }
    } else if (token.startsWith('**')) {
      out.push(<strong key={key++}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('`')) {
      out.push(
        <code className="md-code" key={key++}>
          {token.slice(1, -1)}
        </code>,
      )
    } else if (token.startsWith('<')) {
      const url = token.slice(1, -1)
      out.push(
        <a key={key++} href={url} target="_blank" rel="noreferrer noopener">
          {url}
        </a>,
      )
    } else if (token.startsWith('[')) {
      const link = token.match(/^\[([^\]]*)\]\(([^)\s]+)\)$/)
      if (link) {
        const [, label, href] = link
        const dishId = resolveDocLink(href, props.fromPath)
        // 原文页传 knownIds 做严格校验；答案区没有全量 id 集合，但给了 onOpenDoc，
        // 就允许尝试跳转（抽屉能按 id 加载，失败由抽屉自己提示）。
        const jumpable = dishId && (props.knownIds ? props.knownIds.has(dishId) : !!props.onOpenDoc)
        if (jumpable) {
          out.push(
            <button
              type="button"
              className="md-link doc"
              key={key++}
              onClick={() => props.onOpenDoc?.(dishId)}
              title={`知识库条目：${dishId}`}
            >
              {label || dishId}
            </button>,
          )
        } else if (/^https?:/i.test(href)) {
          out.push(
            <a key={key++} href={href} target="_blank" rel="noreferrer noopener">
              {label || href}
            </a>,
          )
        } else {
          out.push(<span key={key++}>{label}</span>)
        }
      } else {
        out.push(token)
      }
    } else if (token.startsWith('*')) {
      out.push(<em key={key++}>{token.slice(1, -1)}</em>)
    } else {
      out.push(token)
    }
    last = idx + token.length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

function renderBlock(b: MdBlock, props: Props, i: number): ReactNode {
  switch (b.kind) {
    case 'h': {
      const Tag = (b.level === 1 ? 'h2' : b.level === 2 ? 'h3' : 'h4') as 'h2' | 'h3' | 'h4'
      return (
        <Tag key={i} className={`md-h md-h${b.level}`}>
          {inline(b.text, props)}
        </Tag>
      )
    }
    case 'p':
      return (
        <p key={i} className="md-p">
          {inline(b.text, props)}
        </p>
      )
    case 'ul':
      return (
        <ul key={i} className="md-ul">
          {b.items.map((it, j) => (
            <li key={j}>{inline(it, props)}</li>
          ))}
        </ul>
      )
    case 'ol':
      return (
        <ol key={i} className="md-ol" start={b.start}>
          {b.items.map((it, j) => (
            <li key={j}>{inline(it, props)}</li>
          ))}
        </ol>
      )
    case 'quote':
      return (
        <blockquote key={i} className="md-quote">
          {inline(b.text, props)}
        </blockquote>
      )
    case 'code':
      return (
        <pre key={i} className="md-pre">
          <code>{b.code}</code>
        </pre>
      )
    case 'image': {
      const url = imageUrlFor(props.fromPath, b.src)
      if (!url) return null
      return <MdImage key={i} url={url} alt={b.alt} block />
    }
    case 'hr':
      return <hr key={i} className="md-hr" />
    case 'table':
      return (
        <div className="md-table-wrap" key={i}>
          <table className="md-table">
            <thead>
              <tr>
                {b.head.map((c, j) => (
                  <th key={j}>{inline(c, props)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {b.rows.map((row, j) => (
                <tr key={j}>
                  {row.map((c, k) => (
                    <td key={k}>{inline(c, props)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )
    default:
      return null
  }
}

/** 把知识库原文 Markdown 渲染成页面排版（不拼 HTML 字符串）。 */
export function MarkdownView(props: Props) {
  const blocks = parseMarkdown(normalizeSource(props.source))
  return <div className="md-doc">{blocks.map((b, i) => renderBlock(b, props, i))}</div>
}

/**
 * 行内 Markdown（图片 / 加粗 / 代码 / 链接），供答案卡片、步骤、小贴士复用。
 * 与原文页共用同一套链接解析和图片路径规则。
 */
export function InlineMarkdown({ text, fromPath, onOpenDoc, knownIds }: {
  text: string
  fromPath: string
  onOpenDoc?: (dishId: string) => void
  knownIds?: Set<string>
}) {
  return <>{inline(text, { source: '', fromPath, onOpenDoc, knownIds })}</>
}