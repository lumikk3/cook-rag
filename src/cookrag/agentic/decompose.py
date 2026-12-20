"""问题分解（规格 11.3 / T18）：复合问题拆成 ≤4 个子问题，并行标记必须真并行。

DECISION: 离线规则分解（识别「三菜一汤」「一日三餐」「一周菜谱」等结构），
无 LLM 时按固定槽位拆分；超过 4 个子问题转 Plan（T10）。
"""
from __future__ import annotations

import re

_MAX_SUB = 4


def should_decompose(query: str) -> bool:
    return bool(re.search(r"(三菜一汤|四菜一汤|一日三餐|三餐|一周|菜谱|菜单|安排)", query))


def decompose(query: str) -> list[dict]:
    """返回 [{sub, parallel:bool}]，parallel=True 的子问题可并发执行。"""
    subs: list[dict] = []
    if "三菜一汤" in query:
        subs = [
            {"sub": "推荐一道荤菜", "parallel": True},
            {"sub": "推荐一道素菜", "parallel": True},
            # 原文没有「半荤菜」这个分类，按字面拆会让答案误称「原文没写」；
            # 改写成结构诉求，检索侧用「有肉有菜」标签找荤素搭配的家常菜。
            {"sub": "推荐一道有肉有菜的家常菜", "parallel": True},
            {"sub": "推荐一道汤", "parallel": True},
        ]
    elif re.search(r"(一日三餐|三餐)", query):
        subs = [
            {"sub": "早餐推荐", "parallel": True},
            {"sub": "午餐推荐", "parallel": True},
            {"sub": "晚餐推荐", "parallel": True},
        ]
    elif "一周" in query:
        for day in ["周一", "周二", "周三"]:
            subs.append({"sub": f"{day}晚餐推荐", "parallel": True})
    else:
        # 通用：按顿数拆
        for meal in ["午餐", "晚餐"]:
            subs.append({"sub": f"{meal}推荐", "parallel": True})
    return subs[:_MAX_SUB]
