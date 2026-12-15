import type { ReactNode } from 'react'

/**
 * 抽屉里的小段正文渲染：只处理菜谱正文里真实出现的行内语法 —— 链接、行内代码、
 * 加粗、斜体，以及语料里的 `\*` 转义星号（`4cm\*4cm\*4cm`）。
 * 不做 HTML 拼接，也不引第三方 markdown 库。
 */
const TOKEN = /(`[^`]+`|\[[^\]\n]*\]\([^)\s]+\)|<https?:\/\/[^>\s]+>|\*\*[^*\n]+\*\*|\\\*|\*[^*\n]+\*)/g

interface Props {
  text: string
}

export function InlineText({ text }: Props) {
  const out: ReactNode[] = []
  let last = 0
  let key = 0

  for (const m of text.matchAll(TOKEN)) {
    const idx = m.index ?? 0
    if (idx > last) out.push(text.slice(last, idx))
    const token = m[0]

    if (token.startsWith('`')) {
      out.push(
        <code className="inline-code" key={key++}>
          {token.slice(1, -1)}
        </code>,
      )
    } else if (token.startsWith('[')) {
      const link = token.match(/^\[([^\]]*)\]\(([^)\s]+)\)$/)
      if (!link) {
        out.push(token)
      } else {
        const [, label, href] = link
        if (/^https?:/i.test(href)) {
          out.push(
            <a key={key++} href={href} target="_blank" rel="noreferrer noopener" title={href}>
              {label || href}
            </a>,
          )
        } else {
          // 语料内部的相对链接（./xxx.md）：在抽屉里没有跳转目标，只保留文字
          out.push(label || href)
        }
      }
    } else if (token.startsWith('<')) {
      const url = token.slice(1, -1)
      out.push(
        <a key={key++} href={url} target="_blank" rel="noreferrer noopener" title={url}>
          {url}
        </a>,
      )
    } else if (token.startsWith('**')) {
      out.push(<strong key={key++}>{token.slice(2, -2)}</strong>)
    } else if (token === '\\*') {
      out.push('*')
    } else if (token.startsWith('*')) {
      out.push(<em key={key++}>{token.slice(1, -1)}</em>)
    } else {
      out.push(token)
    }

    last = idx + token.length
  }

  if (last < text.length) out.push(text.slice(last))
  return <>{out}</>
}