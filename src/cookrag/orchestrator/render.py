"""离线答案渲染（规格书 13.3 降级路径）：在线由 LLM 接管，这里保证无 LLM 也能出人话。

模板只输出「菜名 / 分类中文 / 用时」这类可读信息，不再打印 score、dish_id、category 枚举。
"""
from __future__ import annotations

from ..common.models import IntentResult, IntentType, ToolResult

CATEGORY_LABEL = {
    "meat_dish": "荤菜",
    "vegetable_dish": "素菜",
    "staple": "主食",
    "aquatic": "水产",
    "breakfast": "早餐",
    "soup": "汤羹",
    "drink": "饮品",
    "dessert": "甜点",
    "condiment": "调料",
    "semi-finished": "半成品",
    "tips": "技巧",
}


def category_label(cats: list[str] | str | None) -> str:
    """把 ['soup'] / 'soup' 这类枚举翻成中文，绝不原样吐给用户。"""
    if not cats:
        return ""
    if isinstance(cats, str):
        cats = [cats]
    labels = [CATEGORY_LABEL.get(c, c) for c in cats if c]
    return "、".join(labels[:2])


def _unwrap(r):
    if isinstance(r, ToolResult):
        return r.data, r
    return r, None


def render_answer(intent: IntentResult, tool_results: list, query: str) -> str:
    t = intent.type
    if t == IntentType.CHITCHAT:
        return "你好～我是「尝尝咸淡」，可以帮你找菜谱、换算分量、查替代。你想做什么菜？"
    if t == IntentType.OUT_OF_SCOPE:
        return "这个问题超出了菜谱范围，我只擅长做饭相关的事，可以换个菜谱问题问我。"
    if t == IntentType.PREFERENCE_UPDATE:
        data, _ = _unwrap(tool_results[0]) if tool_results else ({}, None)
        items = data.get("items") if isinstance(data, dict) else None
        if items:
            return "记下了，以后推荐会避开这些。"
        # 没抽到具体偏好时不能空口说「记下了」：确认话术必须和真实写入一致
        return "我没听清要记什么，可以说得具体些，比如「以后不吃香菜」或「我对花生过敏」。"
    if t == IntentType.INGREDIENT_SUBSTITUTE:
        data, _ = _unwrap(tool_results[0]) if tool_results else ([], None)
        if not data:
            return "语料里没找到明确的替代方案，建议保持原配方或自行判断。"
        names = "、".join(d.get("name") or d.get("display_name") or "" for d in data if isinstance(d, dict))
        return f"可以参考这几道用到同类食材的菜：{names}。具体用料见引用。"
    if t == IntentType.PORTION_CALC:
        return _render_portion(tool_results)
    if t == IntentType.RECIPE_DETAIL:
        return _render_detail(tool_results)
    if t == IntentType.KNOWLEDGE_QUERY:
        return _render_knowledge(tool_results)
    if t == IntentType.MEAL_PLAN:
        return _render_mealplan(tool_results)
    # 推荐
    return _render_recommend(tool_results, intent)


def _render_mealplan(results: list) -> str:
    if not results:
        return "配餐生成失败。"
    data, _ = _unwrap(results[0])
    if not isinstance(data, dict):
        return str(data)
    lines = [f"给你安排了 {data.get('filled')}/{data.get('total')} 餐："]
    for slot in data.get("plan", []):
        dish = slot.get("dish")
        name = dish["name"] if dish else "（这一餐没配上，可换关键词重试）"
        lines.append(f"{slot.get('goal')}：{name}")
    return "\n".join(lines)


def _render_recommend(results: list, intent: IntentResult) -> str:
    if not results:
        return "没找到相关菜谱，换个关键词试试。"
    data, _ = _unwrap(results[0])
    dishes = data or []
    if not dishes:
        return "没找到符合条件的菜谱，可以放宽限制再试。"
    lines = ["这些比较合适，按顺序挑一道就行："]
    for i, d in enumerate(dishes, 1):
        bits = [category_label(d.get("category"))]
        if d.get("time_minutes"):
            bits.append(f"约 {d['time_minutes']} 分钟")
        meta = "，".join(b for b in bits if b)
        lines.append(f"{i}. {d['name']}" + (f"（{meta}）" if meta else ""))
    return "\n".join(lines)


def _is_knowledge_doc(rec: dict) -> bool:
    if not rec:
        return False
    if "tips" in (rec.get("category") or []):
        return True
    return str(rec.get("dish_id") or "").startswith("tips/")


def _render_knowledge(results: list) -> str:
    """知识类问题（微波炉怎么用、油温判断等）的离线兜底：直接给用法要点，不做菜谱推荐。"""
    from ..tools.recipe import _load_recipes

    recipes = _load_recipes()
    knowledge: list[dict] = []
    dishes: list[dict] = []
    seen: set[str] = set()

    for r in results:
        data, _ = _unwrap(r)
        if isinstance(data, dict):
            rows = [data]
        elif isinstance(data, list):
            rows = [d for d in data if isinstance(d, dict)]
        else:
            continue
        for d in rows:
            did = d.get("dish_id")
            if not did or did in seen:
                continue
            rec = recipes.get(did)
            if not rec:
                continue
            seen.add(did)
            if _is_knowledge_doc(rec):
                knowledge.append(rec)
            else:
                dishes.append(rec)

    if knowledge:
        lines: list[str] = []
        for rec in knowledge[:2]:
            name = rec.get("display_name") or rec.get("name") or "相关技巧"
            intro = str(rec.get("intro") or "").strip()
            tips = [str(t).strip() for t in (rec.get("tips") or []) if str(t).strip()]
            lines.append(f"【{name}】")
            if intro:
                # 知识文档正文集中在 intro，500 字会切掉禁忌/参数，兜底也要给足
                lines.append(intro[:1400])
            for tip in tips[:10]:
                lines.append(f"· {tip}")
        return "\n".join(lines)

    if dishes:
        # 检索只召回了菜谱、没有知识文档：不能硬说「这些比较合适」，要先说明没找到直接答案
        lines = ["没有找到直接的用法说明，下面这些菜谱可能相关："]
        for i, rec in enumerate(dishes[:3], 1):
            name = rec.get("display_name") or rec.get("name") or "未命名菜谱"
            lines.append(f"{i}. {name}")
        return "\n".join(lines)

    return ("关于这个问题，库里暂时没有可靠的用法说明。可以换个更具体的说法"
            "（比如具体厨具、食材或操作步骤），我再帮你查。")


def _render_detail(results: list) -> str:
    if not results:
        return "未找到菜谱详情。"
    data, tr = _unwrap(results[0])
    # DECISION: 「未找到该菜」这类兜底现在是 ok=False 的 ToolResult（message 即文案），
    # 不再把裸 dict 当菜谱渲染——那会输出「【None】」。
    if tr is not None and not tr.ok:
        return tr.message or "未找到菜谱详情。"
    if not isinstance(data, dict):
        return str(data)
    out = [f"【{data.get('display_name')}】{data.get('intro', '')}"]
    # 同名多版本提示：现在挂在 ToolResult.trace["matches"] 上，裸 dict 兼容旧写法
    if len(results) > 1:
        last_data, last_tr = _unwrap(results[-1])
        matches = ((last_tr.trace or {}).get("matches")
                   if isinstance(last_tr, ToolResult) else None)
        if matches is None and isinstance(results[-1], dict):
            matches = results[-1].get("matches")
        if matches and len(matches) > 1:
            out.append(f"⚠️ 这道菜在语料里有 {len(matches)} 个版本，先给你看第一个。")
    ings = data.get("ingredients", [])
    if ings:
        out.append("用料：")
        for ing in ings:
            amt = "适量" if ing.get("amount") is None else f"{ing['amount']} {ing.get('unit') or ''}".strip()
            out.append(f"  - {ing['name']}：{amt}")
    steps = data.get("steps", [])
    if steps:
        out.append("步骤：")
        for s in steps:
            out.append(f"  {s.get('index')}. {s.get('action')}")
    tips = data.get("tips", [])
    if tips:
        out.append("小贴士：")
        for t in tips:
            out.append(f"  · {t}")
    return "\n".join(out)


def _render_portion(results: list) -> str:
    # 兜底说明（缺菜名/人数、未找到菜）是 ok=False 的 ToolResult，文案直接用 message
    if results:
        data0, tr0 = _unwrap(results[0])
        if tr0 is not None and not tr0.ok and tr0.message:
            return tr0.message
    if len(results) < 2:
        return "信息不足，需要菜名和人数。"
    data, _ = _unwrap(results[1])
    if not isinstance(data, dict):
        return "分量换算失败。"
    out = [f"按 {data.get('servings')} 人份换算"
           + (f"（基准 {data.get('base_servings')} 人，系数 {data.get('factor')}）"
              if data.get("base_servings") else "（原文没标基准，先按原方给）")]
    for ing in data.get("ingredients", []):
        amt = "适量" if ing.get("amount") is None else f"{ing['amount']} {ing.get('unit') or ''}".strip()
        out.append(f"  - {ing['name']}：{amt}")
    return "\n".join(out)
