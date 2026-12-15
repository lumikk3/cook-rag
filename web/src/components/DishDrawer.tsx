import { useEffect, useMemo, useState } from 'react'
import { getDish } from '../api'
import type { Ingredient, Recipe } from '../types'
import { extractImages, stripImages } from '../lib/media'
import { CloseIcon } from './Icons'
import { InlineText } from './InlineText'
import './dish-media.css'

interface Props {
  dishId: string | null
  onClose: () => void
}

function fmtAmount(ing: Ingredient): string {
  if (ing.amount == null) return ing.unit ?? '适量'
  const n = Number.isInteger(ing.amount) ? String(ing.amount) : ing.amount.toFixed(1)
  return `${n}${ing.unit ? ` ${ing.unit}` : ''}`
}

export function DishDrawer({ dishId, onClose }: Props) {
  const [recipe, setRecipe] = useState<Recipe | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)
  const [active, setActive] = useState(0)
  const [broken, setBroken] = useState<Set<string>>(new Set())

  useEffect(() => {
    if (!dishId) return
    const ac = new AbortController()
    setLoading(true)
    setFailed(false)
    setRecipe(null)
    setActive(0)
    setBroken(new Set())
    getDish(dishId, ac.signal)
      .then((r) => {
        if (!r) setFailed(true)
        setRecipe(r)
      })
      .catch(() => setFailed(true))
      .finally(() => setLoading(false))
    return () => ac.abort()
  }, [dishId])

  useEffect(() => {
    if (!dishId) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [dishId, onClose])

  // 原文里的 `![成品](./微波炉鸡蛋羹.jpg)` 抽成图库；加载失败的图直接不显示，不占位。
  // 必须放在任何 return 之前，否则 drawer 关闭时 hook 数量变化会直接白屏。
  const images = useMemo(
    () => (recipe ? extractImages(recipe.intro, recipe.source_path) : []),
    [recipe],
  )

  if (!dishId) return null

  const difficulty = recipe?.difficulty ?? null

  const gallery = images.filter((im) => !broken.has(im.url))
  const heroIndex = gallery.length > 0 ? Math.min(active, gallery.length - 1) : 0
  const hero = gallery[heroIndex]
  const introText = recipe ? stripImages(recipe.intro).split('预估')[0].trim() : ''

  return (
    <div className="drawer-layer" role="dialog" aria-modal="true" aria-label="菜谱详情">
      <div className="drawer-scrim" onClick={onClose} />
      <aside className="drawer">
        <div className="drawer-top">
          <span className="drawer-kicker">菜谱详情</span>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭">
            <CloseIcon />
          </button>
        </div>

        {loading && <p className="drawer-muted">正在读取菜谱…</p>}
        {failed && <p className="drawer-muted">未找到这道菜（dish_id 可能已变更）。</p>}

        {recipe && (
          <div className="drawer-body">
            <h2 className="drawer-title">{recipe.display_name}</h2>
            <p className="drawer-path">{recipe.dish_id}</p>

            <div className="chip-row">
              {recipe.category.map((c) => (
                <span className="chip" key={c}>{c}</span>
              ))}
              {recipe.flavor.map((f) => (
                <span className="chip ghost" key={f}>{f}</span>
              ))}
              {difficulty != null && <span className="chip ghost">难度 {difficulty}/5</span>}
              {recipe.time_minutes != null && <span className="chip ghost">{recipe.time_minutes} 分钟</span>}
              {recipe.servings != null && <span className="chip ghost">{recipe.servings} 人份</span>}
            </div>

            {hero && (
              <figure className="dish-hero">
                <a
                  className="dish-hero-frame"
                  href={hero.url}
                  target="_blank"
                  rel="noreferrer noopener"
                  title={`${hero.alt || recipe.display_name} · 查看大图`}
                >
                  <img
                    src={hero.url}
                    alt={hero.alt || `${recipe.display_name} 成品图`}
                    loading="eager"
                    decoding="async"
                    onError={() => setBroken((prev) => new Set(prev).add(hero.url))}
                  />
                </a>
                {hero.alt && <figcaption>{hero.alt}</figcaption>}
              </figure>
            )}

            {gallery.length > 1 && (
              <div className="dish-thumbs" role="tablist" aria-label="更多配图">
                {gallery.map((im, i) => (
                  <button
                    key={im.url}
                    type="button"
                    role="tab"
                    aria-selected={i === heroIndex}
                    aria-label={im.alt || `配图 ${i + 1}`}
                    className={i === heroIndex ? 'dish-thumb active' : 'dish-thumb'}
                    onClick={() => setActive(i)}
                  >
                    <img src={im.url} alt="" loading="lazy" decoding="async" />
                  </button>
                ))}
              </div>
            )}

            {introText && (
              <p className="drawer-intro">
                <InlineText text={introText} />
              </p>
            )}

            {recipe.ingredients.length > 0 && (
              <section className="block">
                <h4 className="block-title">用料</h4>
                <dl className="ing-grid">
                  {recipe.ingredients.map((ing, i) => (
                    <div className="ing-row" key={`${ing.name}-${i}`}>
                      <dt>
                        {ing.name}
                        {ing.optional && <span className="opt">（可选）</span>}
                      </dt>
                      <dd>{fmtAmount(ing)}</dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}

            {recipe.steps.length > 0 && (
              <section className="block">
                <h4 className="block-title">步骤</h4>
                <ol className="step-list">
                  {recipe.steps.map((s) => (
                    <li key={s.index}>
                      <span className="step-no" aria-hidden="true">{s.index}</span>
                      <span>
                        <InlineText text={s.action} />
                        {(s.heat || s.duration_minutes != null) && (
                          <em className="step-tag">
                            {[s.heat, s.duration_minutes != null ? `${s.duration_minutes} 分钟` : null]
                              .filter(Boolean)
                              .join(' · ')}
                          </em>
                        )}
                      </span>
                    </li>
                  ))}
                </ol>
              </section>
            )}

            {recipe.tips.length > 0 && (
              <section className="block">
                <h4 className="block-title">小贴士</h4>
                <ul className="tip-list">
                  {recipe.tips.map((t, i) => (
                    <li key={i}>
                      <InlineText text={t} />
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <p className="source-line">来源：{recipe.source_path}</p>
          </div>
        )}
      </aside>
    </div>
  )
}
