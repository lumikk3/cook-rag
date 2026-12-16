import { beforeEach, describe, expect, it, vi } from 'vitest'

const KEY = 'cookrag.user.v1'

async function freshUser() {
  vi.resetModules()
  return await import('../../src/lib/user')
}

beforeEach(() => {
  window.localStorage.clear()
})

describe('匿名用户标识', () => {
  it('首次生成 u- 前缀的随机标识并持久化，后续返回值稳定', async () => {
    const { getUserId } = await freshUser()
    const first = getUserId()
    expect(first).toMatch(/^u-[a-z0-9]{8}$/)
    expect(window.localStorage.getItem(KEY)).toBe(first)
    expect(getUserId()).toBe(first)
  })

  it('localStorage 已有值时直接复用', async () => {
    window.localStorage.setItem(KEY, 'u-preset01')
    const { getUserId } = await freshUser()
    expect(getUserId()).toBe('u-preset01')
  })
})