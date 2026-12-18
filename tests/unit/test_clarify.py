"""引导式追问的回归测试。

这批用例来自真实使用中被打回的问题：有明确主料的推荐题被拦成
「先定个方向吧」，是答非所问里最伤的一种。
"""
from __future__ import annotations

import pytest

from cookrag.agentic.clarify import check


@pytest.mark.parametrize("query", [
    "我想吃鸭子，有没有推荐的菜",
    "夏天没胃口，推荐几道清爽开胃的菜。",
    "推荐几道家常菜",
    "想吃点清淡的",
    "有没有适合带饭的菜",
    "周末请客想做个硬菜",
])
def test_should_not_clarify_when_condition_present(query: str) -> None:
    need, question, options = check(query, "recipe_recommend", has_dish=False)
    assert need is False, f"有明确条件却被追问：{query} -> {question}"
    assert options == []


@pytest.mark.parametrize("query", [
    "今天吃什么",
    "随便",
    "不知道吃啥",
    "推荐一下",
    "推荐点菜",
])
def test_should_clarify_when_no_condition(query: str) -> None:
    need, question, options = check(query, "recipe_recommend", has_dish=False)
    assert need is True
    assert question
    assert len(options) >= 3


def test_non_recommend_intent_never_clarifies() -> None:
    need, _, _ = check("今天吃什么", "recipe_detail", has_dish=True)
    assert need is False

def test_vague_allergy_needs_clarify() -> None:
    need, q, opts = check("周末请客，有几个朋友说忌口但没说清，我该怎么问、菜单怎么设计？",
                          "meal_plan", False)
    assert need and q and len(opts) == 4
