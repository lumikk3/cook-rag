"""离线答案渲染（规格书 13.3 降级路径）：在线由 LLM 接管，这里保证无 LLM 也能出人话。

模板只输出「菜名 / 分类中文 / 用时」这类可读信息，不再打印 score、dish_id、category 枚举。
"""
from __future__ import annotations

import re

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


_META = re.compile(
    r"(记录.{0,6}(吗|么)|日志|审计|你(是谁|叫什么|能做|会做|能帮|会帮|能看|会看|能联网|能上网)|"
    r"数据(是从哪|来源|哪来)|照片|图片|识别|菜谱.*(从哪|来源)|你怎么知道|隐私|原文|核对|出处|"
    r"(网上|网络).{0,8}(查|来源|还是|数据)|(查|来源).{0,4}(网上|网络))")


def meta_answer(query: str) -> str | None:
    """系统/能力类问题的确定性回答：不检索、不编，口径固定且与实现一致。"""
    q = query or ""
    if re.search(r"(记录|日志|审计)", q):
        return ("会记录。注入拦截、越权索取这类安全事件会写审计日志，只记请求类型、时间和处理结果，"
                "不会把菜谱以外的内容存下来；日志只用于排障和追溯，不对外提供。")
    if re.search(r"(原文|核对|出处|依据)", q):
        return ("每条菜谱回答都带引用，点开菜名就能看到 HowToCook 的原文；用量、步骤、用时"
                "都能逐条对照，原文没写的会明确标成「经验建议」，你可以直接核对。")
    if re.search(r"(数据|菜谱).{0,6}(从哪|来源|哪来)|你怎么知道|菜谱库|库里|"
                 r"(网上|网络).{0,8}(查|来源|还是|数据)|(查|来源).{0,4}(网上|网络)", q):
        return ("菜谱来自开源的 HowToCook 菜谱库（当前收录 393 道），另外有按原文整理的厨房常识文档。"
                "回答里的每条引用都会标出菜名，你可以点开核对原文，不靠我口说；"
                "只有本地确实没有时才会联网，并把来源标成「来自网络，未必准确」。")
    if re.search(r"(联网|上网)", q):
        return ("可以，但默认先查本地菜谱库；只有本地没有可靠结果时才联网，并把来源标成"
                "「来自网络，未必准确」。你也可以关掉联网，只用库内资料。")
    if re.search(r"(照片|图片|识别)", q):
        return ("能看懂照片里的菜和食材：上传后我先识别出菜名或主料，再按库里的原文回答；"
                "识别不准时我会直接说拿不准，不会硬猜。图片只用于这一轮识别，"
                "不写进你的长期偏好。")
    if re.search(r"(你是谁|叫什么)", q):
        return ("我是「尝尝咸淡」，一个基于菜谱库的做饭助手：能按食材和约束找菜、讲具体做法、"
                "换算分量、给替代方案。所有做法和用量都能追到原文引用。")
    if re.search(r"(你(能做|会做|能帮|会帮)|你能做什么|你会什么|能帮我做什么)", q):
        return ("我能做四类事：按条件推荐菜、讲某道菜的原文做法、按人数换算分量、查食材替代；"
                "还能看图识菜、查做饭历史。下单付款、医疗诊断这类事我不做。")
    return None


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
        names = [str(d.get("name") or d.get("display_name"))
                 for d in data if isinstance(d, dict) and (d.get("name") or d.get("display_name"))]
        if not names:
            # 早前这里会拼出一个「、、、、」的空列表回答：data 有行但没名字时
            # 必须退回到「没有明确替代方案」，不能把空字符串当答案。
            return "语料里没找到明确的替代方案，建议保持原配方或自行判断。"
        return f"可以参考这几道用到同类食材的菜：{'、'.join(names[:5])}。具体用料见引用。"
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
