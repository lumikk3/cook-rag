"""P1 结构化元数据覆盖回归：派生标签必须来自原文，且覆盖率达到门槛。"""
from __future__ import annotations

import json

import pytest

from cookrag.settings import get_settings

RECIPES = get_settings().processed_dir / "recipes.jsonl"
pytestmark = pytest.mark.skipif(
    not RECIPES.exists(), reason="需要本地构建的 recipes.jsonl；CI 干净检出不含语料")


def _dishes() -> list[dict]:
    rows = [json.loads(line) for line in RECIPES.open(encoding="utf-8")]
    return [r for r in rows if "tips" not in (r.get("category") or [])]


def test_metadata_coverage_meets_p1_floor():
    dishes = _dishes()
    assert len(dishes) >= 300
    covered = {
        field: sum(1 for r in dishes if r.get(field))
        for field in ("time_minutes", "difficulty", "tools", "cuisine",
                      "flavor", "servings")
    }
    # 语料原文没写的字段允许为空，但覆盖率不能退回「几乎全空」。
    assert covered["time_minutes"] >= 350
    assert covered["difficulty"] == len(dishes)
    assert covered["tools"] >= 120
    assert covered["cuisine"] >= 70
    assert covered["flavor"] >= 250
    assert covered["servings"] >= 180


def test_xiang_cuisine_is_discoverable_for_profile_preference():
    dish = next(r for r in _dishes() if r["display_name"] == "小炒黄牛肉")
    assert "湘菜" in dish["cuisine"]
    assert dish["time_minutes"] and dish["time_minutes"] > 0
