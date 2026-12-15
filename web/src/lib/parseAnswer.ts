// 把后端 render_answer 的纯文本解析成结构化段落，用于排版渲染。
// 期望格式：
//   【菜名】简介……
//   预估烹饪难度：★★★★
//   预估卡路里：3847 大卡
//   ⚠️ 这道菜在语料中有 4 个版本……
//   用料：
//     - 五花肉：300.0 g
//   步骤：
//     1. ……
//   小贴士：
//     · ……

export interface ParsedIngredient {
  name: string
  amount: string
}

export interface ParsedAnswer {
  title: string | null
  intro: string[]
  meta: string[]
  warning: string | null
  ingredients: ParsedIngredient[]
  steps: string[]
  tips: string[]
  other: string[]
}

type Section = 'head' | 'ingredients' | 'steps' | 'tips'

const HEADING = /^(用料|食材|步骤|做法|小贴士|提示)[:：]$/

export function parseAnswer(raw: string): ParsedAnswer {
  const out: ParsedAnswer = {
    title: null,
    intro: [],
    meta: [],
    warning: null,
    ingredients: [],
    steps: [],
    tips: [],
    other: [],
  }
  let section: Section = 'head'

  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t) {
      if (section === 'head' && out.intro.length > 0 && out.intro[out.intro.length - 1] !== '') {
        out.intro.push('')
      }
      continue
    }

    if (HEADING.test(t)) {
      const key = t.replace(/[:：]$/, '')
      if (key === '用料' || key === '食材') section = 'ingredients'
      else if (key === '步骤' || key === '做法') section = 'steps'
      else section = 'tips'
      continue
    }

    // 标题行：【菜名】剩余文案
    if (t.startsWith('【')) {
      const end = t.indexOf('】')
      if (end > 0) {
        out.title = t.slice(1, end)
        const rest = t.slice(end + 1).trim()
        if (rest) out.intro.push(rest)
        continue
      }
    }

    if (t.includes('个版本')) {
      out.warning = t.replace(/^⚠️?\s*/, '')
      continue
    }
    if (/^预估/.test(t)) {
      out.meta.push(t)
      continue
    }

    if (section === 'ingredients') {
      const item = t.replace(/^[-·•]\s*/, '')
      const m = item.match(/^(.+?)[:：]\s*(.+)$/)
      if (m) out.ingredients.push({ name: m[1].trim(), amount: m[2].trim() })
      else out.ingredients.push({ name: item, amount: '' })
      continue
    }

    if (section === 'steps') {
      out.steps.push(t.replace(/^\d+[.、)]\s*/, ''))
      continue
    }

    if (section === 'tips') {
      out.tips.push(t.replace(/^[-·•]\s*/, ''))
      continue
    }

    if (out.title !== null && out.intro.length === 0) out.intro.push(t)
    else out.intro.push(t)
  }

  return out
}
