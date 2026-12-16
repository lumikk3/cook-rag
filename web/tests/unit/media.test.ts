import { describe, expect, it } from 'vitest'
import { extractImages, imageUrlFor, resolveDocAsset, stripImages } from '../../src/lib/media'

describe('resolveDocAsset', () => {
  it('相对当前文档目录解析', () => {
    expect(resolveDocAsset('dishes/aquatic/清蒸鲈鱼/清蒸鲈鱼.md', './成品.jpg'))
      .toBe('dishes/aquatic/清蒸鲈鱼/成品.jpg')
  })

  it('文档在根目录时相对路径仍在根下', () => {
    expect(resolveDocAsset('dish.md', './img.jpg')).toBe('img.jpg')
  })

  it('.. 可回退但不能跳出语料根', () => {
    expect(resolveDocAsset('a/b/x.md', '../c.jpg')).toBe('a/c.jpg')
    expect(resolveDocAsset('x.md', '../etc/passwd')).toBeNull()
  })

  it('绝对路径一律拒绝', () => {
    expect(resolveDocAsset('a/x.md', '/etc/passwd')).toBeNull()
    expect(resolveDocAsset('a/x.md', 'C:/windows/x.jpg')).toBeNull()
  })

  it('外链不参与相对路径解析', () => {
    expect(resolveDocAsset('a/x.md', 'https://example.com/x.jpg')).toBeNull()
  })
})

describe('imageUrlFor / extractImages / stripImages', () => {
  it('站内图片换算成 /v1/library/image 地址且经过编码', () => {
    const url = imageUrlFor('dishes/x.md', './成品 图.jpg')
    expect(url).not.toBeNull()
    expect(url).toContain('/v1/library/image?path=')
    expect(url).toContain(encodeURIComponent('dishes/成品 图.jpg'))
  })

  it('外链图片直连', () => {
    expect(imageUrlFor('x.md', 'https://example.com/a.jpg')).toBe('https://example.com/a.jpg')
  })

  it('抽出全部图片并按 url 去重', () => {
    const text = '正文 ![成品](./a.jpg)\n又出现 ![成品](./a.jpg)\n和 ![图2](./b.jpg)'
    const imgs = extractImages(text, 'dishes/x.md')
    expect(imgs.map((i) => i.path)).toEqual(['dishes/a.jpg', 'dishes/b.jpg'])
    expect(imgs[0].alt).toBe('成品')
  })

  it('越界图片被丢弃', () => {
    const imgs = extractImages('![坏图](../../../etc/x.jpg)', 'x.md')
    expect(imgs).toEqual([])
  })

  it('stripImages 去掉图片语法并压缩空白', () => {
    expect(stripImages('前 ![a](b.jpg) 后')).toBe('前 后')
  })
})