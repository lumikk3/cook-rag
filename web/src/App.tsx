import { useEffect, useRef, useState } from 'react'
import { adminInfo, apiClaimAnon, readyz } from './api'
import { useChat } from './hooks/useChat'
import { AnswerBlock } from './components/AnswerBlock'
import { Composer } from './components/Composer'
import { DishDrawer } from './components/DishDrawer'
import { MenuIcon, BowlIcon, SparkIcon, ActivityIcon } from './components/Icons'
import { Sidebar } from './components/Sidebar'
import { LibraryPage } from './components/LibraryPage'
import { TastePage } from './components/TastePage'
import { TracePage } from './components/TracePage'
import { SpinPage } from './components/SpinPage'
import { AuthPage } from './components/AuthPage'
import { sessions, useSessions } from './sessions/store'
import { useRunningIds } from './sessions/runtime'
import { hydrateFromServer, removeSessionRemote, resetPushedCache, startSessionSync, stopSessionSync } from './sessions/sync'
import { auth, useAuth } from './lib/auth'
import { getUserId } from './lib/user'
import type { AdminInfo, Readyz } from './types'

const SUGGESTIONS = [
  '红烧肉怎么做才软烂不腻',
  '有鸡蛋和西红柿，能做什么家常菜',
  '麻婆豆腐的正宗做法',
  '糖醋排骨怎么做',
  '想做三菜一汤，帮我配一下',
]

function useHashRoute() {
  const [hash, setHash] = useState(() => window.location.hash)
  useEffect(() => {
    const onHash = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  return hash
}

export default function App() {
  const route = useHashRoute()
  const { sessions: sessionList, currentId } = useSessions()
  const runningIds = useRunningIds()
  const { messages, running, send, sendImage, stop, unban, resolveUnban } = useChat(currentId)
  const authState = useAuth()
  const loggedIn = Boolean(authState.token && authState.user)
  const [info, setInfo] = useState<AdminInfo | null>(null)
  const [ready, setReady] = useState<Readyz | null>(null)
  const [dishId, setDishId] = useState<string | null>(null)
  const [navOpen, setNavOpen] = useState(false)
  const [zoomImg, setZoomImg] = useState<string | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)

  // 登录后：认领登录前攒的匿名口味 → 拉回服务端会话 → 开始增量同步
  useEffect(() => {
    if (!loggedIn || !authState.user) return
    let alive = true
    const bootstrap = async () => {
      const uid = authState.user?.uid ?? ''
      const flag = `cookrag.claim.${uid}`
      try {
        if (!window.localStorage.getItem(flag)) {
          await apiClaimAnon(getUserId())
          window.localStorage.setItem(flag, '1')
        }
      } catch {
        /* 认领失败不影响主流程 */
      }
      await hydrateFromServer()
      if (alive) startSessionSync()
    }
    void bootstrap()
    return () => {
      alive = false
      stopSessionSync()
    }
  }, [loggedIn, authState.user])

  useEffect(() => {
    if (!loggedIn) return
    let alive = true
    const load = async () => {
      const [i, r] = await Promise.all([adminInfo(), readyz()])
      if (!alive) return
      if (i) setInfo(i)
      if (r) setReady(r)
    }
    load()
    const t = window.setInterval(load, 30000)
    return () => {
      alive = false
      window.clearInterval(t)
    }
  }, [loggedIn])

  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [messages, currentId])

  if (!loggedIn) return <AuthPage />

  const isTrace = route.startsWith('#/trace')
  const isTaste = route.startsWith('#/taste')
  const isLibrary = route.startsWith('#/library')
  const isSpin = route.startsWith('#/spin')
  const openTrace = () => {
    window.location.hash = '#/trace'
  }
  const closeTrace = () => {
    window.location.hash = ''
  }
  const openTaste = () => {
    window.location.hash = '#/taste'
  }
  const openLibrary = () => {
    window.location.hash = '#/library'
  }
  const openSpin = () => {
    window.location.hash = '#/spin'
  }

  if (isTrace) {
    return <TracePage onBack={closeTrace} />
  }

  if (isSpin) {
    return <SpinPage onBack={closeTrace} sessionId={currentId} />
  }

  if (isTaste) {
    return <TastePage onBack={closeTrace} />
  }

  if (isLibrary) {
    return (
      <LibraryPage
        onBack={closeTrace}
        onAsk={(text) => {
          closeTrace()
          void send(text)
        }}
      />
    )
  }

  const handleNewSession = () => {
    sessions.create()
    setNavOpen(false)
  }

  const handleSelectSession = (id: string) => {
    sessions.select(id)
    setNavOpen(false)
  }

  const handleDeleteSession = (id: string) => {
    sessions.remove(id)
    void removeSessionRemote(id)
  }

  const handleLogout = () => {
    stopSessionSync()
    resetPushedCache()
    sessions.reset()
    auth.clear()
  }

  const pickDish = (id: string) => {
    if (!id) return
    setDishId(id)
    setNavOpen(false)
  }

  const empty = messages.length === 0

  return (
    <div className="app">
      <div
        className={navOpen ? 'nav-scrim show' : 'nav-scrim'}
        onClick={() => setNavOpen(false)}
        aria-hidden="true"
      />
      <div className={navOpen ? 'nav-wrap open' : 'nav-wrap'}>
        <Sidebar
          sessions={sessionList}
          sessionId={currentId}
          runningIds={runningIds}
          info={info}
          ready={ready}
          user={authState.user}
          onLogout={handleLogout}
          onPickDish={pickDish}
          onNewSession={handleNewSession}
          onSelectSession={handleSelectSession}
          onDeleteSession={handleDeleteSession}
          onOpenTrace={openTrace}
          onOpenTaste={openTaste}
          onOpenLibrary={openLibrary}
          onOpenSpin={openSpin}
          onClose={navOpen ? () => setNavOpen(false) : undefined}
        />
      </div>

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="icon-btn nav-toggle"
            onClick={() => setNavOpen(true)}
            aria-label="打开菜单"
          >
            <MenuIcon />
          </button>
          <div className="topbar-title">
            <span className="topbar-mark" aria-hidden="true">
              <BowlIcon width={18} height={18} />
            </span>
            <span>今天想吃什么</span>
          </div>
          <div className="topbar-meta">
            <button
              type="button"
              className="icon-btn"
              onClick={openTrace}
              title="链路与审计日志"
              aria-label="链路与审计日志"
            >
              <ActivityIcon />
            </button>
            {ready && (
              <span className="pill">
                {Object.values(ready.checks).filter((c) => c.ok).length}/
                {Object.keys(ready.checks).length} 服务在线
              </span>
            )}
          </div>
        </header>

        <div className="chat-scroll" ref={scrollRef}>
          {empty ? (
            <>
              <section className="welcome">
                <p className="welcome-kicker">基于 HowToCook 开源菜谱语料</p>
                <h1 className="welcome-title">
                  先<span className="accent">尝尝咸淡</span>，<br />
                  再决定今晚做什么。
                </h1>
                <p className="welcome-sub">
                  问做法、报食材、要比方，都可以。答案会标注出自哪一道菜，点开即可看完整菜谱。
                </p>
                <ul className="suggest-list">
                  {SUGGESTIONS.map((s) => (
                    <li key={s}>
                      <button type="button" onClick={() => send(s)} disabled={running}>
                        <SparkIcon width={15} height={15} />
                        <span>{s}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            </>
          ) : (
            <div className="messages">
              {messages.map((m, i) =>
                m.role === 'user' ? (
                  <div className="msg user" key={m.id}>
                    <div className="user-stack">
                      {m.image?.thumbUrl && (
                        <button
                          type="button"
                          className="user-img"
                          onClick={() => setZoomImg(m.image!.thumbUrl)}
                          title="点击放大"
                        >
                          <img src={m.image.thumbUrl} alt="上传的图片" />
                        </button>
                      )}
                      {m.text && <div className="bubble">{m.text}</div>}
                      {m.image?.hint && (
                        <span className="bubble-vision">
                          <span className="vision-tag">AI 识别</span>
                          {m.image.hint}
                        </span>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="msg bot" key={m.id}>
                    <AnswerBlock
                      message={m}
                      onCitation={pickDish}
                      interactive={i === messages.length - 1 && !running}
                      onOption={send}
                    />
                  </div>
                ),
              )}
            </div>
          )}
        </div>

        {unban.length > 0 && (
          <div className="unban-bar">
            {unban.map((u) => (
              <div className="unban-item" key={u.id}>
                <span>
                  你叫停过「{u.value}」，最近又提到 {u.mute_hits} 次。要解除吗？
                </span>
                <div className="unban-actions">
                  <button
                    type="button"
                    className="unban-yes"
                    onClick={() => void resolveUnban(u.id, 'unban')}
                    title="解除叫停，并按「喜欢」记住它"
                  >
                    解除并记住
                  </button>
                  <button
                    type="button"
                    className="unban-soft"
                    onClick={() => void resolveUnban(u.id, 'dismiss_unban')}
                    title="只这一顿想吃，长期记忆不动，叫停继续有效"
                  >
                    只是这次想吃
                  </button>
                  <button
                    type="button"
                    className="unban-ghost"
                    onClick={() => void resolveUnban(u.id, 'keep_mute')}
                    title="继续叫停，并把到期时间再顺延 90 天"
                  >
                    继续叫停
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        <Composer sending={running} onSend={send} onSendImage={sendImage} onStop={stop} />
      </main>

      <DishDrawer dishId={dishId} onClose={() => setDishId(null)} />

      {zoomImg && (
        <div className="img-lightbox" onClick={() => setZoomImg(null)} role="dialog" aria-modal="true">
          <img src={zoomImg} alt="放大查看" />
        </div>
      )}
    </div>
  )
}