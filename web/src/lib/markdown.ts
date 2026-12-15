// 极简 Markdown 解析：只覆盖知识库（HowToCook）里实际出现的语法，
// 输出扁平区块交给 React 渲染，不做 HTML 拼接（避免 dangerouslySetInnerHTML）。

export type MdBlock =
  | { kind: 'h'; level: number; text: string }
  | { kind: 'p'; text: string }
  | { kind: 'ul'; items: string[] }
  | { kind: 'ol'; items: string[]; start: number }
  | { kind: 'code'; lang: string; code: string }
  | { kind: 'quote'; text: string }
  | { kind: 'table'; head: string[]; rows: string[][] }
  | { kind: 'image'; alt: string; src: string }
  | { kind: 'hr' }

const TABLE_SEP = /^\|?[\s:-]*-[\s|:-]*\|?$/

function splitRow(line: string): string[] {
  let s = line.trim()
  if (s.startsWith('|')) s = s.slice(1)
  if (s.endsWith('|')) s = s.slice(0, -1)
  return s.split('|').map((c) => c.trim())
}

const UL = /^[-*+]\s+(.*)$/
const OL = /^(\d{1,2})[.)、]\s+(.*)$/
/** 独占一行的图片：`![成品](./微波炉鸡蛋羹.jpg)` */
const IMG = /^!\[([^\]]*)\]\(([^)\s]+)\)$/

export function parseMarkdown(src: string): MdBlock[] {
  const lines = src.replace(/\r\n?/g, '\n').split('\n')
  const blocks: MdBlock[] = []
  let i = 0

  const isBlockStart = (line: string) =>
    /^#{1,6}\s/.test(line) || UL.test(line) || OL.test(line) || /^>\s?/.test(line) || /^```/.test(line) || /^---+$/.test(line) || line.trim().startsWith('|') || IMG.test(line.trim())

  while (i < lines.length) {
    const raw = lines[i]
    const line = raw.trim()

    if (!line) {
      i += 1
      continue
    }

    // 代码块
    if (line.startsWith('```')) {
      const lang = line.slice(3).trim()
      const buf: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        buf.push(lines[i])
        i += 1
      }
      i += 1
      blocks.push({ kind: 'code', lang, code: buf.join('\n') })
      continue
    }

    // 分隔线
    if (/^---+$/.test(line) || /^\*\*\*+$/.test(line)) {
      blocks.push({ kind: 'hr' })
      i += 1
      continue
    }

    // 独占一行的图片
    const img = line.match(IMG)
    if (img) {
      blocks.push({ kind: 'image', alt: img[1].trim(), src: img[2] })
      i += 1
      continue
    }

    // 标题
    const h = line.match(/^(#{1,6})\s+(.*)$/)
    if (h) {
      blocks.push({ kind: 'h', level: Math.min(4, h[1].length), text: h[2].trim() })
      i += 1
      continue
    }

    // 表格
    if (line.startsWith('|') && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1].trim())) {
      const head = splitRow(line)
      i += 2
      const rows: string[][] = []
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(splitRow(lines[i]))
        i += 1
      }
      blocks.push({ kind: 'table', head, rows })
      continue
    }

    // 引用
    if (/^>\s?/.test(line)) {
      const buf: string[] = []
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        buf.push(lines[i].trim().replace(/^>\s?/, ''))
        i += 1
      }
      blocks.push({ kind: 'quote', text: buf.join(' ') })
      continue
    }

    // 无序列表
    if (UL.test(line)) {
      const items: string[] = []
      while (i < lines.length && UL.test(lines[i].trim())) {
        items.push((lines[i].trim().match(UL)?.[1] ?? '').trim())
        i += 1
      }
      blocks.push({ kind: 'ul', items })
      continue
    }

    // 有序列表
    const ol = line.match(OL)
    if (ol) {
      const start = Number(ol[1]) || 1
      const items: string[] = []
      while (i < lines.length) {
        const m = lines[i].trim().match(OL)
        if (!m) break
        items.push(m[2].trim())
        i += 1
      }
      blocks.push({ kind: 'ol', items, start })
      continue
    }

    // 段落：连续非空行合并，遇到下一个块起始就停
    const buf: string[] = []
    while (i < lines.length) {
      const cur = lines[i]
      if (!cur.trim()) break
      if (buf.length > 0 && isBlockStart(cur.trim())) break
      buf.push(cur.trim())
      i += 1
    }
    blocks.push({ kind: 'p', text: buf.join(' ') })
  }

  return blocks
}

export interface InlineLink {
  text: string
  href: string
}

/** 用于在 Markdown 里找 `.md` 相对链接，交给页面解析成知识库条目。 */
export function resolveDocLink(href: string, fromPath: string): string | null {
  if (!href || /^[a-z]+:/i.test(href) || href.startsWith('#')) return null
  const clean = href.split('#')[0].split('?')[0]
  if (!clean.toLowerCase().endsWith('.md')) return null
  const base = fromPath.split('/').slice(0, -1)
  for (const part of clean.split('/')) {
    if (!part || part === '.') continue
    if (part === '..') base.pop()
    else base.push(part)
  }
  const joined = base.join('/')
  return joined.replace(/\.md$/i, '')
}