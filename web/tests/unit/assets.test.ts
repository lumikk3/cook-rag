import { describe, expect, it } from 'vitest'
import { asset, character } from '../../src/lib/assets'

describe('assets 静态素材地址', () => {
  it('相对 base 拼接，不重复斜杠', () => {
    expect(asset('a.png').endsWith('/a.png')).toBe(true)
    expect(asset('a.png')).not.toContain('//a.png')
    expect(asset('/a.png')).not.toContain('//a.png')
  })

  it('character 指向 characters/ 子目录', () => {
    expect(character('x.jpg')).toContain('characters/x.jpg')
  })
})