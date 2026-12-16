import { describe, expect, it } from 'vitest'
import { parseAnswer } from '../../src/lib/parseAnswer'

describe('parseAnswer', () => {
  it('完整答案：标题/导语/元信息/多版本提示/用料/步骤/小贴士', () => {
    const raw = [
      '【红烧肉】肥而不腻，入口即化',
      '预估烹饪难度：★★★',
      '预估卡路里：1200 大卡',
      '⚠️ 这道菜在语料中有 2 个版本，已合并展示',
      '用料：',
      '- 五花肉：500.0 g',
      '- 冰糖：30.0 g',
      '步骤：',
      '1. 五花肉切块。',
      '2. 小火炒糖色。',
      '小贴士：',
      '· 糖色别炒糊',
    ].join('\n')

    const out = parseAnswer(raw)
    expect(out.title).toBe('红烧肉')
    expect(out.intro).toEqual(['肥而不腻，入口即化'])
    expect(out.meta).toEqual(['预估烹饪难度：★★★', '预估卡路里：1200 大卡'])
    expect(out.warning).toBe('这道菜在语料中有 2 个版本，已合并展示')
    expect(out.ingredients).toEqual([
      { name: '五花肉', amount: '500.0 g' },
      { name: '冰糖', amount: '30.0 g' },
    ])
    expect(out.steps).toEqual(['五花肉切块。', '小火炒糖色。'])
    expect(out.tips).toEqual(['糖色别炒糊'])
  })

  it('空输入返回全空结构', () => {
    const out = parseAnswer('')
    expect(out).toEqual({
      title: null,
      intro: [],
      meta: [],
      warning: null,
      ingredients: [],
      steps: [],
      tips: [],
      other: [],
    })
  })

  it('标题行没有剩余文案时只取标题，不产生导语', () => {
    const out = parseAnswer('【宫保鸡丁】')
    expect(out.title).toBe('宫保鸡丁')
    expect(out.intro).toEqual([])
  })

  it('只有标题的行内空格会被清理', () => {
    const out = parseAnswer('【 清蒸鲈鱼 】   鱼肉鲜嫩')
    expect(out.title).toBe(' 清蒸鲈鱼 ')
    expect(out.intro).toEqual(['鱼肉鲜嫩'])
  })

  it('用料行缺冒号时 amount 为空', () => {
    const out = parseAnswer('用料：\n- 盐')
    expect(out.ingredients).toEqual([{ name: '盐', amount: '' }])
  })

  it('食材/做法/提示 是 用料/步骤/小贴士 的等价标题', () => {
    const out = parseAnswer('食材：\n· 鸡蛋：2 个\n做法：\n1) 打散。\n提示：\n· 火别太大')
    expect(out.ingredients).toEqual([{ name: '鸡蛋', amount: '2 个' }])
    expect(out.steps).toEqual(['打散。'])
    expect(out.tips).toEqual(['火别太大'])
  })

  it('步骤前导编号（1. / 2、 / 3)）统一剥掉', () => {
    const out = parseAnswer('步骤：\n1. 第一步\n2、第二步\n3) 第三步')
    expect(out.steps).toEqual(['第一步', '第二步', '第三步'])
  })

  it('无标题的普通行进导语而非其他段', () => {
    const out = parseAnswer('这是一段没有标题的说明\n第二行')
    expect(out.title).toBeNull()
    expect(out.intro).toEqual(['这是一段没有标题的说明', '第二行'])
  })
})