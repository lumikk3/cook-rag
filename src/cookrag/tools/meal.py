"""配餐工具（规格书 T10）：调用 MealPlanner 并发填充各餐次。"""
from __future__ import annotations

from ..common.models import Filters, ToolResult
from ..plan.dag import MealPlanner
from .registry import Tool


class MealPlanTool(Tool):
    name = "meal_plan"
    description = "生成一日/多日配餐计划，各餐次并发检索，失败餐次降级留空。"

    async def run(self, days: int = 1, meals: int = 3,
                  filters: Filters | None = None) -> ToolResult:
        from .registry import get_registry
        reg = get_registry()

        async def search_fn(**kwargs):
            return await reg.call("search_recipes", **kwargs)

        planner = MealPlanner()
        nodes = planner.build(days, meals)
        out = await planner.execute(nodes, filters or Filters(), search_fn)
        return ToolResult(ok=True, data=out[0])
