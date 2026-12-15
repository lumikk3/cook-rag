// 厨具装饰：与角色插画同一套水彩风格，切成透明 PNG 后由 CSS 负责动。
// 全部 pointer-events:none，纯装饰，不参与交互，也不进无障碍树。
import type { CSSProperties } from 'react'
import { asset } from '../lib/assets'
import './decor.css'

export type KitchenName = 'fork' | 'spoon' | 'whisk' | 'pot'

const SRC: Record<KitchenName, string> = {
  fork: asset('decor/fork.png'),
  spoon: asset('decor/spoon.png'),
  whisk: asset('decor/whisk.png'),
  pot: asset('decor/pot.png'),
}

export function KitchenItem({
  name,
  className = '',
  style,
}: {
  name: KitchenName
  className?: string
  style?: CSSProperties
}) {
  return (
    <img
      className={`k-item k-${name} ${className}`.trim()}
      src={SRC[name]}
      alt=""
      aria-hidden="true"
      draggable={false}
      style={style}
    />
  )
}

/** 对话页空状态：左右两侧的厨具，桌面上才有位置，窄屏整层隐藏。 */
export function ChatDecor() {
  return (
    <div className="chat-decor" aria-hidden="true">
      <KitchenItem name="whisk" className="cd-whisk" />
      <KitchenItem name="pot" className="cd-pot" />
      <KitchenItem name="fork" className="cd-fork" />
      <KitchenItem name="spoon" className="cd-spoon" />
    </div>
  )
}