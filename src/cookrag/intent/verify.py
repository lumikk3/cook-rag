"""意图复核 + 重试（P2）。

流程：FastText/规则先出结论 → LLM 判「对不对」→ 不对就换策略再判，最多 3 次
→ 仍然不收敛就承认没听懂，抛给前端可点选项，而不是硬猜一个继续往下走。
"""
from __future__ import annotations

import json
import re

from ..common.logging import get_logger
from ..common.models import ClarifyOption, IntentResult, IntentType

log = get_logger("intent.verify")

SYSTEM = """你是菜谱助手的意图审核员。给你一句用户输入、系统初步判定的意图和抽取到的实体。
判断「这个意图对不对」：对不对以「用户真正想干什么」为准，不要迁就初步判定。

只输出 JSON：
{"intent":"recipe_recommend|recipe_detail|ingredient_substitute|portion_calc|meal_plan|knowledge_query|preference_update|chitchat|out_of_scope","correct":true,"confidence":0.0,"reason":"一句话"}

意图口径：
- recipe_recommend：想吃点什么、让他推荐菜（没有明确菜名）
- recipe_detail：问某道具体菜的做法/步骤/用量
- ingredient_substitute：某样食材没有，用什么替代
- portion_calc：按人数换算分量
- meal_plan：一日三餐/一周/减脂餐等成套安排
- knowledge_query：烹饪原理、挑选技巧、油温判断这类知识
- preference_update：要求记住/更新长期饮食偏好（不吃、过敏、忌口）
- chitchat：打招呼、闲聊
- out_of_scope：与做菜无关（写代码、天气、翻译等）"""

STRATEGY_HINT = {
    1: "",
    2: "注意：你上一轮给出的判定被用户语境否定过一次。请重新按「用户真正要什么」判断，"
       "不要因为句子里出现菜名就判成 recipe_detail——「红烧肉怎么做」才是 detail，"
       "「想吃红烧肉」是 recommend。",
    3: "最后确认一次：只能在给定的候选意图里选一个最合理的；"
       "如果都不合理，选最接近的那个并把 confidence 打到 0.4 以下。",
}

_LABEL = {
    IntentType.RECIPE_RECOMMEND: "推荐几道菜",
    IntentType.RECIPE_DETAIL: "问某道菜做法",
    IntentType.INGREDIENT_SUBSTITUTE: "食材替代方案",
    IntentType.PORTION_CALC: "按人数换算分量",
    IntentType.MEAL_PLAN: "安排一日/一周菜单",
    IntentType.KNOWLEDGE_QUERY: "问做菜原理/技巧",
    IntentType.PREFERENCE_UPDATE: "记住我的忌口",
    IntentType.CHITCHAT: "闲聊两句",
    IntentType.OUT_OF_SCOPE: "不是做菜问题",
}

_JSON = re.compile(r"\{.*\}", re.S)


def _parse(raw: str) -> dict | None:
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


async def verify_once(query: str, current: IntentType, confidence: float,
                      entities: dict, attempt: int, *, offline: bool = False) -> dict | None:
    """一次复核。返回 {'intent', 'correct', 'confidence', 'reason'}，失败返回 None。"""
    if offline:
        return None
    prompt = (f"用户输入：{query}\n"
              f"初步判定：{current.value}（置信度 {confidence:.2f}）\n"
              f"抽取实体：{json.dumps(entities, ensure_ascii=False)}\n"
              f"候选意图（前 3）：{', '.join(x.value for x in list(_LABEL)[:3])}\n"
              + STRATEGY_HINT.get(attempt, ""))
    try:
        from ..llm.client import get_llm
        raw = await get_llm().generate(SYSTEM, prompt, fast=True, temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        log.warning("intent_verify_failed", error=str(exc)[:100])
        return None
    return _parse(raw)


def options_for(result: IntentResult) -> list[ClarifyOption]:
    """没听懂时给的方向：按候选意图出 3 个可点选项，全部落到 recommend/detail 路径。"""
    opts = [
        ClarifyOption(label="我想让你推荐几道菜", value="推荐几道家常菜"),
        ClarifyOption(label="我想问某道菜的做法", value="红烧肉怎么做"),
        ClarifyOption(label="我想问你做菜的原理技巧", value="怎么判断油温"),
        ClarifyOption(label="我只是随便聊聊", value="随便聊聊"),
    ]
    return opts


def unclear_result(base: IntentResult, chain: list[dict]) -> IntentResult:
    out = base.model_copy(deep=True)
    out.need_clarify = True
    out.unclear = True
    out.clarify_question = "我没太懂你的意思，你是想问哪一类？"
    out.clarify_options = options_for(out)
    out.verify_chain = chain
    return out
