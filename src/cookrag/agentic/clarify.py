"""引导式追问（P1）：用户只说「今天吃什么」这类空约束问题时，先问方向而不是瞎推。

选项是「可直接当下一轮输入」的短句，前端点一下就等于替用户把问题补全了。
"""
from __future__ import annotations

import re

from ..common.models import ClarifyOption

# 明确的「没给条件」的问法
_VAGUE = re.compile(
    r"(今天|今晚|中午|晚上|明天|早饭|午饭|晚饭)?\s*(吃|做|整|来)\s*(点|些)?\s*(什么|啥|嘛)"
    r"|随便|都行|不知道吃(什么|啥)|有什么好吃的|推荐(点|一下|几个)?"
)
# 已经带了明确条件就不追问
_HAS_CONDITION = re.compile(r"(分钟|小时|素|肉|辣|清淡|减脂|低|不要|不吃|忌|人份|个?人|道菜|汤|面|饭|鸡|鱼|肉|蛋|虾|豆腐)")

_BASE_OPTIONS: list[ClarifyOption] = [
    ClarifyOption(label="快手的，20 分钟内", value="想吃快手的，20 分钟内能做好"),
    ClarifyOption(label="有肉的硬菜", value="想吃有肉的硬菜，扎实一点的"),
    ClarifyOption(label="清淡素菜", value="想吃清淡的素菜，少油"),
    ClarifyOption(label="汤或主食，暖胃", value="想喝汤或者吃主食，暖胃一点"),
]


def build_options(profile_items: list[dict] | None = None) -> list[ClarifyOption]:
    """按画像微调第一个选项：有减脂/低盐约束时优先给低负担方向。"""
    opts = [ClarifyOption(**o.model_dump()) for o in _BASE_OPTIONS]
    diets = [it.get("value", "") for it in (profile_items or []) if it.get("kind") == "diet"]
    if any(re.search(r"(减脂|低脂|低盐|低糖|控糖|健身)", d) for d in diets):
        opts[2] = ClarifyOption(label="低脂清淡", value="想吃低脂清淡的，少油少盐")
    return opts


def check(query: str, intent_type: str, has_dish: bool, profile_items: list[dict] | None = None) -> tuple[bool, str | None, list[ClarifyOption]]:
    """只在「推荐类 + 完全没条件」时追问，其余一律放行。"""
    if intent_type not in ("recipe_recommend", "knowledge_query"):
        return False, None, []
    if has_dish:
        return False, None, []
    q = (query or "").strip()
    if len(q) > 18 or _HAS_CONDITION.search(q):
        return False, None, []
    if not _VAGUE.search(q):
        return False, None, []
    question = "先定个方向吧，你想吃哪一类？点一个我就按这个方向挑。"
    return True, question, build_options(profile_items)
