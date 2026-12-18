"""菜名解析不能把 tips/ 知识文档当成菜（微波炉曾是 active_dish，追问被带偏）。"""
from __future__ import annotations

import pytest

from cookrag.orchestrator.orchestrator import _mentions_dish, _resolve_dish_ids
from cookrag.settings import get_settings
from cookrag.tools.recipe import _load_recipes, is_dish

pytestmark = pytest.mark.skipif(
    not (get_settings().processed_dir / "recipes.jsonl").exists(),
    reason="需要本地构建的 recipes.jsonl；CI 干净检出不含语料，跳过数据依赖用例")


def test_kitchenware_tips_not_resolved_as_dish() -> None:
    assert any(r.get("display_name") == "微波炉" for r in _load_recipes().values())
    assert _resolve_dish_ids("微波炉") == []


def test_real_dishes_still_resolve() -> None:
    matches = _resolve_dish_ids("酸辣土豆丝")
    assert matches and all(is_dish(r) for r in matches)


def test_stale_context_dish_not_used_for_new_topic() -> None:
    assert _mentions_dish("大盘鸡会不会太辣", "新疆大盘鸡")
    assert not _mentions_dish("米饭要不要也前一晚装好", "新疆大盘鸡")
