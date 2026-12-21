"""引导式追问（P1）：用户只说「今天吃什么」这类空约束问题时，先问方向而不是瞎推。

选项是「可直接当下一轮输入」的短句，前端点一下就等于替用户把问题补全了。
"""
from __future__ import annotations

import re

from ..common.models import ClarifyOption

# 明确的「没给条件」的问法。注意：裸的「推荐」不能算——
# 「我想吃鸭子，有没有推荐的菜」里有明确主料，此前会被误判成空约束。
_VAGUE = re.compile(
    r"(今天|今晚|中午|晚上|明天|早饭|午饭|晚饭)?\s*(吃|做|整|来)\s*(点|些)?\s*(什么|啥|嘛)"
    r"|随便|都行|不知道吃(什么|啥)|有什么好吃的"
    r"|^推荐(点|一下|几个)?(菜|吃的|什么)?[。！!？?]*$"
)
# 已经带了明确条件就不追问。主料/类目词要尽量全：漏一个（如「鸭」）就会把
# 有明确诉求的推荐题拦成「你想吃哪一类」，这是最伤体验的一种答非所问。
_HAS_CONDITION = re.compile(
    r"(分钟|小时|素|肉|辣|清淡|减脂|低|不要|不吃|忌|人份|个?人|道菜|汤|面|饭|粥|粉|"
    r"鸡|鸭|鹅|鱼|虾|蟹|贝|牛|羊|猪|蛋|豆腐|"
    r"甜|酸|咸|软|脆|凉|热|清爽|开胃|夏天|冬天|胃口|早餐|午餐|晚餐|夜宵|"
    r"家常|带饭|便当|请客|宴客|下饭)"
)

_BASE_OPTIONS: list[ClarifyOption] = [
    ClarifyOption(label="快手的，20 分钟内", value="想吃快手的，20 分钟内能做好"),
    ClarifyOption(label="有肉的硬菜", value="想吃有肉的硬菜，扎实一点的"),
    ClarifyOption(label="清淡素菜", value="想吃清淡的素菜，少油"),
    ClarifyOption(label="汤或主食，暖胃", value="想喝汤或者吃主食，暖胃一点"),
]


def build_options(profile_items: list[dict] | None = None) -> list[ClarifyOption]:
    """按画像微调第一个选项：有减脂/低盐约束时优先给低负担方向。"""
    opts = [ClarifyOption(**o.model_dump()) for o in _BASE_OPTIONS]
    diets = [it.get("value", "") for it in (profile_items or [])
             if it.get("kind") == "diet" and (it.get("status") or "active") == "active"]
    if any(re.search(r"(减脂|低脂|低盐|低糖|控糖|健身)", d) for d in diets):
        opts[2] = ClarifyOption(label="低脂清淡", value="想吃低脂清淡的，少油少盐")
    return opts


def check(query: str, intent_type: str, has_dish: bool, profile_items: list[dict] | None = None) -> tuple[bool, str | None, list[ClarifyOption]]:
    """只在「推荐类 + 完全没条件」时追问，其余一律放行。"""
    if intent_type not in ("recipe_recommend", "knowledge_query", "meal_plan"):
        return False, None, []
    if has_dish:
        return False, None, []
    q = (query or "").strip()
    # 「朋友说忌口但没说清」：忌口是硬约束，先问实再排菜单，不能按没条件硬配
    if re.search(r"(忌口|不吃|过敏).{0,10}(没说清|说不清|不清楚|不知道|没说)", q):
        question = "朋友的忌口得先问实：是过敏还是单纯不爱吃？先勾一下，我按这个排菜单。"
        opts = [
            ClarifyOption(label="有人过敏（花生/海鲜）", value="有朋友花生、海鲜过敏，菜单避开"),
            ClarifyOption(label="不吃辣", value="有朋友不吃辣，全部做不辣的"),
            ClarifyOption(label="不吃香菜和葱", value="有朋友不吃香菜和葱，菜里都别放"),
            ClarifyOption(label="有人吃素", value="有朋友吃素，需要安排素菜"),
        ]
        return True, question, opts
    if len(q) > 18 or _HAS_CONDITION.search(q):
        return False, None, []
    if not _VAGUE.search(q):
        return False, None, []
    question = "先定个方向吧，你想吃哪一类？点一个我就按这个方向挑。"
    return True, question, build_options(profile_items)
