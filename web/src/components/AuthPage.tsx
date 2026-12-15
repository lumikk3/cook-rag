import { useState } from 'react'
import { apiLogin, apiRegister } from '../api'
import { auth } from '../lib/auth'
import { asset, character } from '../lib/assets'
import './auth.css'

type Mode = 'login' | 'register'

export function AuthPage() {
  const [mode, setMode] = useState<Mode>('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const submit = async () => {
    const u = username.trim()
    if (!u || !password) {
      setError('账号和密码都要填')
      return
    }
    setBusy(true)
    setError('')
    try {
      const res =
        mode === 'login'
          ? await apiLogin(u, password)
          : await apiRegister(u, password, displayName.trim() || u)
      if (!res.ok || !res.data) {
        setError(res.message || (mode === 'login' ? '登录失败' : '注册失败'))
        return
      }
      auth.setSession(res.data.token, res.data.refresh_token, {
        uid: res.data.user.uid,
        username: res.data.user.username,
        display_name: res.data.user.display_name,
        created_at: res.data.user.created_at ?? undefined,
      })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-page">
      <div className="auth-art">
        <div className="auth-art-inner">
          <span className="auth-kicker">尝尝咸淡 · 菜谱问答</span>
          <h1>
            先<span className="accent">尝尝咸淡</span>，
            <br />
            再决定今晚做什么。
          </h1>
          <p className="auth-sub">
            393 道菜谱、口味画像、随机会诊——登录之后，你聊过的每一顿都记在你自己名下。
          </p>
          <img className="auth-chef" src={character('ask.png')} alt="厨师小助手" />
          <ul className="auth-points">
            <li>
              <b>记住你的口味</b>
              <span>忌口和过敏直接过滤，喜欢的会往前排</span>
            </li>
            <li>
              <b>会话跟着账号走</b>
              <span>换台电脑登录，历史对话照样在</span>
            </li>
            <li>
              <b>随时能删干净</b>
              <span>画像、会话、审计记录都按账号隔离</span>
            </li>
          </ul>
        </div>

        <div className="auth-plate" aria-hidden="true">
          <span className="auth-plate-glow" />
          <img className="auth-plate-img" src={asset('illustrations/dish-stew.png')} alt="" />
          <div className="auth-chit auth-chit-top">
            <b>今日推荐</b>
            红烧肉 · 90 分钟 · 难度 ★★★☆
          </div>
          <div className="auth-chit auth-chit-bottom">
            <b>随口一问</b>
            微波炉热鸡蛋为什么会炸
          </div>
        </div>
      </div>

      <div className="auth-form-wrap">
        <div className="auth-card">
          <div className="auth-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={mode === 'login' ? 'auth-tab active' : 'auth-tab'}
              onClick={() => {
                setMode('login')
                setError('')
              }}
            >
              登录
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={mode === 'register' ? 'auth-tab active' : 'auth-tab'}
              onClick={() => {
                setMode('register')
                setError('')
              }}
            >
              注册
            </button>
          </div>

          <p className="auth-lead">
            {mode === 'login'
              ? '用你的账号进去，接着上次的对话继续。'
              : '账号 3–24 位（字母/数字/_-.），密码 6 位以上、不要纯数字。'}
          </p>

          <label className="auth-field">
            <span>账号</span>
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="例如 xiaoming"
              autoComplete="username"
              spellCheck={false}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void submit()
              }}
            />
          </label>

          {mode === 'register' && (
            <label className="auth-field">
              <span>称呼（可选）</span>
              <input
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="想让助手怎么叫你"
                maxLength={24}
              />
            </label>
          )}

          <label className="auth-field">
            <span>密码</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === 'login' ? '输入密码' : '至少 6 位，别全是数字'}
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void submit()
              }}
            />
          </label>

          {error && <p className="auth-error" role="alert">{error}</p>}

          <button type="button" className="auth-submit" onClick={submit} disabled={busy}>
            {busy ? '请稍候…' : mode === 'login' ? '登录' : '注册并进入'}
          </button>

          <p className="auth-foot">
            {mode === 'login' ? (
              <>
                还没有账号？
                <button type="button" className="auth-link" onClick={() => setMode('register')}>
                  用 30 秒注册一个
                </button>
              </>
            ) : (
              <>
                已经有账号了？
                <button type="button" className="auth-link" onClick={() => setMode('login')}>
                  直接登录
                </button>
              </>
            )}
          </p>
          <p className="auth-note">首次登录会自动把登录前攒下的口味记忆认领到账号里。</p>
        </div>
      </div>
    </div>
  )
}