import { useCallback, useEffect, useRef, useState } from 'react'
import { getSpinQuestions, spinMeal } from '../api'
import type { SpinQuestion } from '../api'
import type { SpinResult } from '../types'
import { ArrowLeftIcon, SparkIcon } from './Icons'
import { character } from '../lib/assets'
import { DishDrawer } from './DishDrawer'
import './spin.css'

type Phase = 'idle' | 'ask' | 'rolling' | 'reveal'

const DICE_FACES = ['⚀', '⚁', '⚂', '⚃', '⚄', '⚅']
const PIPS: Record<number, number[]> = {
  1: [4],
  2: [0, 8],
  3: [0, 4, 8],
  4: [0, 2, 6, 8],
  5: [0, 2, 4, 6, 8],
  6: [0, 2, 3, 5, 6, 8],
}

export function SpinPage({ onBack, sessionId }: { onBack: () => void; sessionId?: string }) {
  const [phase, setPhase] = useState<Phase>('idle')
  const [questions, setQuestions] = useState<SpinQuestion[]>([])
  const [step, setStep] = useState(0)
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const [picked, setPicked] = useState<string>('')
  const [face, setFace] = useState(1)
  const [result, setResult] = useState<SpinResult | null>(null)
  const [error, setError] = useState('')
  const [dishId, setDishId] = useState<string | null>(null)
  const resultRef = useRef<SpinResult | null>(null)
  // 上一批已展示的菜，「再掷一把」时传给后端避开
  const prevIdsRef = useRef<string[]>([])

  useEffect(() => {
    void getSpinQuestions().then((qs) => setQuestions(qs))
  }, [])

  const start = () => {
    setAnswers({})
    setStep(0)
    setPicked('')
    setResult(null)
    setError('')
    prevIdsRef.current = []
    setPhase('ask')
  }

  const current = questions[step]

  const choose = (value: string) => {
    if (!current) return
    const next = { ...answers, [current.id]: value }
    setAnswers(next)
    setPicked(value)
    window.setTimeout(() => {
      setPicked('')
      if (step + 1 < questions.length) {
        setStep(step + 1)
      } else {
        void roll(next)
      }
    }, 190)
  }

  const roll = useCallback(async (finalAnswers: Record<string, string>, excludeIds: string[] = []) => {
    setPhase('rolling')
    setResult(null)
    resultRef.current = null
    // 骰子在转的同时就把请求发出去，转完刚好有结果，不用让用户干等
    const req = spinMeal(finalAnswers, excludeIds, sessionId || '').then((r) => {
      resultRef.current = r
      if (r) prevIdsRef.current = r.dishes.map((d) => d.dish_id)
      if (!r) setError('后端没给出结果，检查一下服务是否在跑')
      return r
    })
    // 兜底：后端真卡住了也别把用户锁在「骰子在滚」这一屏
    const guard = window.setTimeout(() => {
      if (!resultRef.current) {
        setError('后端起反应有点慢，再掷一次试试')
        setPhase('reveal')
      }
    }, 14000)
    const t0 = Date.now()
    const timer = window.setInterval(() => setFace(1 + Math.floor(Math.random() * 6)), 80)
    await req
    const rest = Math.max(0, 2400 - (Date.now() - t0))
    window.setTimeout(() => {
      window.clearInterval(timer)
      window.clearTimeout(guard)
      const r = resultRef.current
      if (r) {
        setFace(r.dice)
        setResult(r)
        window.setTimeout(() => setPhase('reveal'), 620)
      } else {
        window.setTimeout(() => setPhase('reveal'), 200)
      }
    }, rest)
  }, [sessionId])

  // 「再掷一把」：保留刚才的选择，只重新抽签，并避开上一批菜；
  // 「重来」（header）才是清空答案、回到第一问。
  const again = () => {
    if (Object.keys(answers).length === 0) {
      start()
      return
    }
    setError('')
    void roll(answers, prevIdsRef.current)
  }

  return (
    <div className={`spin-page phase-${phase}`}>
      <header className="spin-top">
        <button type="button" className="icon-btn" onClick={onBack} aria-label="返回对话">
          <ArrowLeftIcon />
        </button>
        <div className="spin-head-text">
          <h1>今天吃什么？</h1>
          <p>五个小问题，一把骰子。它不认识你，但会挑得挺准。</p>
        </div>
        {phase !== 'idle' && (
          <button type="button" className="spin-quiet" onClick={start}>
            重来
          </button>
        )}
      </header>

      {phase === 'idle' && (
        <section className="spin-hero">
          <div className="spin-hero-copy">
            <span className="spin-kicker">随机 · 有依据 · 会话内稳定</span>
            <h2>
              别纠结了，
              <br />
              让它替你掷一把。
            </h2>
            <p>
              告诉我今天想吃什么味道、想吃鸡还是猪、想配什么菜——然后我掷骰子，
              从 393 道菜里给你端三道出来，每道都标清楚出自哪份菜谱。
            </p>
            <button type="button" className="spin-start" onClick={start}>
              <SparkIcon width={16} height={16} />
              开始，我饿了
            </button>
            <span className="spin-hero-note">同一套选择会给同一批菜；想换口味就点「再掷一把」。</span>
          </div>
          <div className="spin-hero-art">
            <span className="spin-bubble">今儿想吃点什么？</span>
            <img
              className="spin-hero-chef"
              src={character('ask.png')}
              alt="厨师小助手在问你话"
            />
          </div>
        </section>
      )}

      {phase === 'ask' && current && (
        <section className="spin-ask">
          <div className="spin-ask-art">
            <img src={character('ask.png')} alt="" />
          </div>
          <div className="spin-dialog">
            <div className="spin-progress">
              {questions.map((q, i) => (
                <span
                  key={q.id}
                  className={i < step ? 'dot done' : i === step ? 'dot now' : 'dot'}
                  aria-hidden="true"
                />
              ))}
              <em>
                第 {step + 1} / {questions.length} 问
              </em>
            </div>
            <h3 className="spin-question">{current.title}</h3>
            <p className="spin-hint">{current.hint}</p>
            <div className="spin-options">
              {current.options.map((o) => (
                <button
                  type="button"
                  key={o.value}
                  className={picked === o.value ? 'spin-option picked' : 'spin-option'}
                  onClick={() => choose(o.value)}
                >
                  <span className="spin-option-emoji" aria-hidden="true">
                    {o.emoji}
                  </span>
                  <span className="spin-option-text">
                    <b>{o.label}</b>
                    <small>{o.desc}</small>
                  </span>
                </button>
              ))}
            </div>
            {step > 0 && (
              <button type="button" className="spin-back" onClick={() => setStep(step - 1)}>
                ← 上一问
              </button>
            )}
          </div>
        </section>
      )}

      {(phase === 'rolling' || (phase === 'reveal' && !result)) && (
        <section className="spin-rolling">
          <div className="spin-roll-art">
            <img src={character('dice.png')} alt="" className="roll-chef" />
          </div>
          <div className="spin-dice" aria-hidden="true">
            {Array.from({ length: 9 }).map((_, i) => (
              <span key={i} className={PIPS[face]?.includes(i) ? 'pip on' : 'pip'} />
            ))}
            <em className="spin-dice-face">{DICE_FACES[face - 1]}</em>
          </div>
          <p className="spin-roll-text">
            {error || (phase === 'rolling' ? '骰子在桌上滚……' : '这一把不太顺，再喊它一次')}
          </p>
          {phase === 'reveal' && !result && (
            <button type="button" className="spin-start" onClick={again}>
              再来一次
            </button>
          )}
        </section>
      )}

      {phase === 'reveal' && result && (
        <section className="spin-paper-wrap">
          <div className="spin-paper">
            <div className="paper-roll" aria-hidden="true" />
            <div className="paper-body">
              <div className="paper-head">
                <div>
                  <span className="paper-kicker">今日签 · 骰子点数 {result.dice}</span>
                  <h3>{result.opening || '骰子说，就这三道。'}</h3>
                </div>
                <img className="paper-chef" src={character('note.png')} alt="厨师递出纸条" />
              </div>

              <div className="paper-answers">
                {questions.map((q) => {
                  const v = result.answers[q.id]
                  const opt = q.options.find((o) => o.value === v)
                  if (!opt) return null
                  return (
                    <span key={q.id} className="paper-answer">
                      {opt.emoji} {opt.label}
                    </span>
                  )
                })}
                {result.excluded.length > 0 && (
                  <span className="paper-answer excluded">已避开：{result.excluded.join('、')}</span>
                )}
                {result.muted_excluded && result.muted_excluded.length > 0 && (
                  <span className="paper-answer excluded">
                    已避开你叫停的：{result.muted_excluded.join('、')}
                  </span>
                )}
                {result.mute_relaxed && (
                  <span className="paper-answer repeat">叫停的菜太常见，这次放宽了</span>
                )}
                {result.avoided_previous && (
                  <span className="paper-answer avoided">已避开上一把的菜</span>
                )}
                {result.repeat_relaxed && (
                  <span className="paper-answer repeat">符合条件的菜不多，这把可能和上一把重复</span>
                )}
              </div>

              <ol className="paper-dishes">
                {result.dishes.map((d, i) => (
                  <li key={d.dish_id} className={`paper-dish d${i + 1}`}>
                    <div className="dish-rank">{i + 1}</div>
                    <div className="dish-main">
                      <div className="dish-head-row">
                        <h4>{d.name}</h4>
                        <button
                          type="button"
                          className="dish-open"
                          onClick={() => setDishId(d.dish_id)}
                        >
                          看做法 →
                        </button>
                      </div>
                      <div className="dish-tags">
                        {d.category.map((c) => (
                          <span key={c}>{c}</span>
                        ))}
                        {d.time_minutes && <span>{d.time_minutes} 分钟</span>}
                        {d.difficulty && <span>难度 {d.difficulty}</span>}
                      </div>
                      {d.line && <p className="dish-line">{d.line}</p>}
                      {d.why.length > 0 && (
                        <ul className="dish-why">
                          {d.why.map((w) => (
                            <li key={w.dim}>{w.text}</li>
                          ))}
                        </ul>
                      )}
                      <p className="dish-source">
                        来源：{d.source.label}
                        <span> · MIT 许可</span>
                      </p>
                    </div>
                  </li>
                ))}
              </ol>

              <div className="paper-foot">
                <span>
                  从 {result.pool_size} 道符合条件的菜里随机抽出（同一会话同样的选择结果固定）
                  {result.relaxed?.length
                    ? `（这道组合太冷门，放宽了${result.relaxed
                        .map((r) => ({ veg: '配菜', protein: '主料', time: '时间' }[r] ?? r))
                        .join('、')}条件）`
                    : ''}
                  {' '}· 耗时 {result.elapsed_ms}ms
                </span>
                <div className="paper-actions">
                  <button type="button" className="spin-quiet" onClick={again}>
                    再掷一把
                  </button>
                  <button type="button" className="spin-start small" onClick={onBack}>
                    回去问问怎么做
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      <DishDrawer dishId={dishId} onClose={() => setDishId(null)} />
    </div>
  )
}