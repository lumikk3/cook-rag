// 静态素材地址：站点挂在 /app 下且 vite base 是 './'，
// 所以图片一律用相对 BASE_URL 拼，别写死 /characters/...
const BASE = import.meta.env.BASE_URL || './'

export function asset(name: string): string {
  return `${BASE.replace(/\/?$/, '/')}${name.replace(/^\//, '')}`
}

export const character = (file: string) => asset(`characters/${file}`)