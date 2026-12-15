// 稳定的匿名用户标识：长期画像按它隔离，换浏览器就是另一个人。
const KEY = 'cookrag.user.v1'

let cached = ''

export function getUserId(): string {
  if (cached) return cached
  try {
    const raw = window.localStorage.getItem(KEY)
    if (raw) {
      cached = raw
      return cached
    }
  } catch {
    /* 隐私模式下退化为内存态 */
  }
  cached = `u-${Math.random().toString(36).slice(2, 10)}`
  try {
    window.localStorage.setItem(KEY, cached)
  } catch {
    /* ignore */
  }
  return cached
}
