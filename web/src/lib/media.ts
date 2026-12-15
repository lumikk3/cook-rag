// 语料配图解析：HowToCook 的正文里图片写成 `![成品](./微波炉鸡蛋羹.jpg)`，
// 图片文件和 .md 放在同一个菜谱目录里。前端不能直接用相对路径（会被解析到 SPA 路由上），
// 所以统一换算成 `/v1/library/image?path=<语料相对路径>`，由后端只读地吐文件。

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? ''

/** Markdown 图片语法：`![alt](src)`，src 里容忍 `()` 之外的一切字符 */
const MD_IMAGE = /!\[([^\]]*)\]\(([^)\s]+)\)/g
const EXTERNAL = /^(?:https?:|data:|blob:)/i

export interface DocImage {
  alt: string
  /** 正文里写的原始 src */
  src: string
  /** 语料根下的相对路径（外链时原样保留） */
  path: string
  /** 可直接放进 <img src> 的地址 */
  url: string
}

/** 把 `./a.jpg` 相对当前文档路径解析成语料根相对路径；越界/外链返回 null */
export function resolveDocAsset(fromPath: string, src: string): string | null {
  const raw = (src || '').trim()
  if (!raw || EXTERNAL.test(raw)) return null
  if (raw.startsWith('/') || /^[A-Za-z]:/.test(raw)) return null // 绝对路径一律不认
  const base = (fromPath || '').split('/').filter(Boolean).slice(0, -1)
  for (const part of raw.split('/')) {
    if (!part || part === '.') continue
    if (part === '..') {
      if (base.length === 0) return null // 想跳出语料根
      base.pop()
      continue
    }
    base.push(part)
  }
  return base.length > 0 ? base.join('/') : null
}

export function corpusImageUrl(relPath: string): string {
  return `${BASE}/v1/library/image?path=${encodeURIComponent(relPath)}`
}

/** 单个 src → 可渲染地址（外链直连） */
export function imageUrlFor(fromPath: string, src: string): string | null {
  const raw = (src || '').trim()
  if (!raw) return null
  if (EXTERNAL.test(raw)) return raw
  const rel = resolveDocAsset(fromPath, raw)
  return rel ? corpusImageUrl(rel) : null
}

/** 抽出正文里的全部图片，按出现顺序去重 */
export function extractImages(text: string, fromPath: string): DocImage[] {
  const out: DocImage[] = []
  const seen = new Set<string>()
  for (const m of (text || '').matchAll(MD_IMAGE)) {
    const alt = (m[1] || '').trim()
    const src = m[2]
    const url = imageUrlFor(fromPath, src)
    if (!url || seen.has(url)) continue
    seen.add(url)
    out.push({ alt, src, path: resolveDocAsset(fromPath, src) ?? src, url })
  }
  return out
}

/** 去掉图片语法，剩下的文字还能当导语用 */
export function stripImages(text: string): string {
  return (text || '').replace(MD_IMAGE, ' ').replace(/[ \t]{2,}/g, ' ').trim()
}