import { beforeEach, describe, expect, it, vi } from 'vitest'

const KEY = 'cookrag.auth.v1'

async function freshAuth() {
  vi.resetModules()
  return await import('../../src/lib/auth')
}

beforeEach(() => {
  window.localStorage.clear()
})

describe('auth 登录态', () => {
  it('初始为空且未登录', async () => {
    const { auth, authHeader } = await freshAuth()
    expect(auth.snapshot()).toEqual({ token: '', refresh: '', user: null, checked: false })
    expect(auth.isLoggedIn()).toBe(false)
    expect(authHeader()).toEqual({})
  })

  it('setSession 写入内存态并持久化到 localStorage', async () => {
    const { auth, authHeader, authToken } = await freshAuth()
    auth.setSession('tok-1', 'ref-1', { uid: 'u1', username: 'alice', display_name: 'Alice' })

    expect(auth.snapshot()).toMatchObject({ token: 'tok-1', refresh: 'ref-1', checked: true })
    expect(auth.isLoggedIn()).toBe(true)
    expect(authHeader()).toEqual({ Authorization: 'Bearer tok-1' })
    expect(authToken()).toBe('tok-1')

    const saved = JSON.parse(window.localStorage.getItem(KEY) ?? '{}')
    expect(saved.token).toBe('tok-1')
    expect(saved.user.uid).toBe('u1')
    // refresh 与 token 一起落盘，但不暴露在快照外
    expect(saved.refresh).toBe('ref-1')
  })

  it('clear 清空登录态并删除持久化数据', async () => {
    const { auth } = await freshAuth()
    auth.setSession('tok', 'ref', { uid: 'u2', username: 'bob', display_name: 'Bob' })
    auth.clear()
    expect(auth.isLoggedIn()).toBe(false)
    expect(window.localStorage.getItem(KEY)).toBeNull()
  })

  it('启动时从 localStorage 恢复，但 checked 为 false（待 /auth/me 校验）', async () => {
    window.localStorage.setItem(KEY, JSON.stringify({
      token: 'old-tok',
      refresh: 'old-ref',
      user: { uid: 'u3', username: 'carol', display_name: 'Carol' },
    }))
    const { auth } = await freshAuth()
    expect(auth.snapshot()).toMatchObject({ token: 'old-tok', checked: false })
    expect(auth.isLoggedIn()).toBe(true)
  })

  it('坏数据按未登录处理', async () => {
    window.localStorage.setItem(KEY, '{not json')
    const { auth } = await freshAuth()
    expect(auth.isLoggedIn()).toBe(false)
  })

  it('订阅者在状态变化时收到通知，退订后不再收到', async () => {
    const { auth } = await freshAuth()
    const seen = vi.fn()
    const off = auth.subscribe(seen)
    auth.setSession('t', 'r', { uid: 'u4', username: 'dave', display_name: 'Dave' })
    expect(seen).toHaveBeenCalledTimes(1)
    off()
    auth.clear()
    expect(seen).toHaveBeenCalledTimes(1)
  })

  it('setUser 更新用户并标记 checked', async () => {
    const { auth } = await freshAuth()
    auth.setSession('t', 'r', { uid: 'u5', username: 'e', display_name: 'E' })
    auth.setUser({ uid: 'u5', username: 'e', display_name: 'E2' })
    expect(auth.snapshot().user?.display_name).toBe('E2')
    expect(auth.snapshot().checked).toBe(true)
  })
})