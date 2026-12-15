"""快速筛除层（规格书 7.2 fast 档）：规则拦截偏好更新、闲聊、超范围。

命中即返回，不再进主分类器。规则必须高精度，宁可不拦也别误拦。
"""
from __future__ import annotations

import re

from ..common.models import Entities, IntentResult, IntentType

_PREFERENCE_EXCLUDE = re.compile(
    r"(?:我|俺)(?:不|讨厌|忌)(?:喜欢|要|放|吃|碰)([一-龥、，,\s]{1,10})")
_PREFERENCE_INCLUDE = re.compile(r"(?:我喜欢|我要|给我)([一-龥、，,\s]{1,10})")
_PREFERENCE_TASTE = re.compile(r"(少放|多放|少油|(?<!多)少盐|多辣|清淡|重口)")
_PREFERENCE_STOP = re.compile(r"(推荐|一个|什么|菜|做|食谱|安排|菜单|步骤|做法|道菜)")

_CHITCHAT_EXACT = {"你好", "您好", "hi", "hello", "在吗", "谢谢", "感谢", "再见", "拜拜"}
_CHITCHAT_RE = re.compile(r"(你是谁|你叫什么|讲个?笑话|你是啥)")
_OUT_OF_SCOPE = re.compile(
    r"(天气|股票|基金|房价|编程|代码|python|java|翻译|写作文|数学题|电影|电视剧|游戏|旅游)")


def _clean_item(raw: str) -> str:
    # 「我不吃香菜，来点素菜」只取第一个分句，避免把整句当忌口
    item = re.split(r"[，,、。；;！!？?]", raw.strip())[0]
    return item.strip(" 、，,的了哦呀吗呢")


# 一句话里同时有「想吃/做点什么」的诉求时，不要被偏好更新短路掉推荐
_FOOD_REQUEST = re.compile(r"(吃|菜|做|饭|汤|面|炒|煮|蒸|炖|拌)")
# 配餐类诉求（三餐/菜单/几菜几汤）必须先交给主分类器，「给我排一日三餐」不能被「给我」骗成偏好
_MEAL_SIGNAL = re.compile(r"(三餐|一日|一周|菜单|食谱|套餐|几菜几汤|三菜一汤|安排)")


def screen(query: str) -> IntentResult | None:
    """命中可直接判定的意图则返回 IntentResult，否则 None（交给主分类器）。"""
    q = query.strip()
    low = q.lower()
    if low in _CHITCHAT_EXACT or q in _CHITCHAT_EXACT or _CHITCHAT_RE.search(q):
        return IntentResult(type=IntentType.CHITCHAT, confidence=0.9)
    if _OUT_OF_SCOPE.search(q):
        return IntentResult(type=IntentType.OUT_OF_SCOPE, confidence=0.8)
    inc: list[str] = []
    exc: list[str] = []
    m = _PREFERENCE_EXCLUDE.search(q)
    if m:
        item = _clean_item(m.group(1))
        if item and len(item) <= 8:
            exc.append(item)
    m = _PREFERENCE_INCLUDE.search(q)
    if m:
        item = _clean_item(m.group(1))
        # 过滤「给我推荐一个菜」这类非偏好的请求
        if item and len(item) <= 8 and not _PREFERENCE_STOP.search(item):
            inc.append(item)
    if _PREFERENCE_TASTE.search(q):
        inc.append("口味调整")
    if inc or exc:
        # 偏好 + 具体诉求混在一句（如「我不吃香菜，来点素菜」）→ 交给主分类器走检索，
        # 偏好本身由 P4 的自动抽取在回答后写入画像，不会丢。
        if _MEAL_SIGNAL.search(q):
            return None
        if _FOOD_REQUEST.search(q) and len(q) > 8:
            return None
        return IntentResult(
            type=IntentType.PREFERENCE_UPDATE, confidence=0.85,
            entities=Entities(ingredients=inc, exclusions=exc),
        )
    return None
