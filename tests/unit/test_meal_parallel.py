"""配餐槽位并发回归：串行 4 个槽位会吃掉 4 倍检索时间。"""
from __future__ import annotations

import asyncio
import time

from cookrag.common.models import Filters, ToolResult
from cookrag.tools import recipe as recipe_mod
from cookrag.tools import registry as reg_mod
from cookrag.tools.meal import MealPlanTool


async def test_slot_fetches_run_in_parallel(monkeypatch):
    calls: list[list[str]] = []

    class FakeRegistry:
        async def call(self, name, **kwargs):
            await asyncio.sleep(0.08)
            calls.append(list(kwargs["filters"].category))
            n = len(calls)
            return ToolResult(ok=True, data=[{"dish_id": f"d{n}", "name": f"d{n}"}])

    monkeypatch.setattr(reg_mod, "get_registry", lambda: FakeRegistry())
    monkeypatch.setattr(recipe_mod, "_load_recipes", lambda: {})
    slots = [{"categories": [c], "goal": c}
             for c in ("meat_dish", "vegetable_dish", "soup", "staple")]
    started = time.perf_counter()
    res = await MealPlanTool()._run_slots(slots, Filters(), query="三菜一汤")
    elapsed = time.perf_counter() - started
    assert len(calls) == 4
    assert res.trace and res.trace["parallel_slots"] is True
    assert res.data["filled"] == 4
    # 串行 4×80ms 至少 320ms；并发应在 250ms 内完成
    assert elapsed < 0.25
