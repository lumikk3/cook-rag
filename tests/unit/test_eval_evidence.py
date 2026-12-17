"""忠实性判官看到的证据必须覆盖答案能引用的全部内容（曾经只给前 12 种料/前 8 步）。"""
from __future__ import annotations

import pytest

from cookrag.eval.suites import _evidence_of
from cookrag.settings import get_settings
from cookrag.tools.recipe import _load_recipes

pytestmark = pytest.mark.skipif(
    not (get_settings().processed_dir / "recipes.jsonl").exists(),
    reason="需要本地构建的 recipes.jsonl；CI 干净检出不含语料，跳过数据依赖用例")


def _key(name: str) -> str:
    return next(k for k, r in _load_recipes().items() if r.get("display_name") == name)


def test_evidence_includes_all_ingredients_and_steps() -> None:
    ev = _evidence_of([{"dish_id": _key("冷吃兔")}])
    assert "用时 90 分钟" in ev
    assert "香叶" in ev          # 第 13 种用料，旧实现截在第 12 种
    assert "白芝麻" in ev        # 第 17 种用料
    assert "放置一夜更加入味" in ev  # 第 10 步，旧实现截在前 8 步


def test_evidence_keeps_multiple_citations() -> None:
    ev = _evidence_of([{"dish_id": _key("冷吃兔")}, {"dish_id": _key("黄油鸡")}])
    assert "冷吃兔" in ev and "黄油鸡" in ev
    assert ev.count("步骤：") == 2
