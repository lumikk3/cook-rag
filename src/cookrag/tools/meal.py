"""配餐工具（规格书 T10）：调用 MealPlanner 并发填充各餐次。"""
from __future__ import annotations

import asyncio
import re

from ..common.models import Citation, Filters, ToolResult
from ..plan.dag import MealPlanner
from .registry import Tool


class MealPlanTool(Tool):
    name = "meal_plan"
    description = "生成一日/多日配餐计划，或按「几菜几汤」的席面要求配一桌，失败餐次降级留空。"

    async def run(self, days: int = 1, meals: int = 3,
                  filters: Filters | None = None,
                  slots: list[dict] | None = None,
                  query: str = "") -> ToolResult:
        if slots:
            return await self._run_slots(slots, filters or Filters(), query)
        from .registry import get_registry
        reg = get_registry()

        collected: list[Citation] = []

        async def search_fn(**kwargs):
            # 配餐的每个餐次只需要「按类目和约束拿到候选」，不需要为 3-6 个
            # 餐次各跑一次 CPU cross-encoder；快速预排可把整条工具压进 12s 超时。
            res = await reg.call("search_recipes", fast=True, **kwargs)
            for c in getattr(res, "citations", None) or []:
                collected.append(c)
            return res

        planner = MealPlanner()
        nodes = planner.build(days, meals)
        out = await planner.execute(nodes, filters or Filters(), search_fn)
        # 配餐也要带引用：此前 generic 分支只回 plan，answer 里推荐了菜却没有任何出处，
        # 前端看不到「引用了哪份原文」，评测也会按「无引用」判失败。
        seen: set[str] = set()
        cits: list[Citation] = []
        for c in collected:
            if c.dish_id in seen:
                continue
            seen.add(c.dish_id)
            cits.append(c)
        return ToolResult(ok=True, data=out[0], citations=cits)

    async def _fetch_slot(self, reg, slot: dict, base: Filters, query: str,
                          no_soup: bool) -> list[dict]:
        cats = list(slot.get("categories") or [])
        f = base.model_copy(update={"category": cats or base.category})
        # 槽位只需要候选，不需要图通道；图链接在 fast=True 下仍是主要慢点。
        res = await reg.call("search_recipes", query=query or str(slot.get("goal") or ""),
                             filters=f, top_k=5, fast=True, graph_mode="off")
        cands = list(res.data or [])
        if no_soup:
            dry = [d for d in cands
                   if not re.search(r"(汤|羹|粥|煲)", str(d.get("name") or ""))]
            cands = dry or cands
        return cands

    async def _run_slots(self, slots: list[dict], base: Filters, query: str = "") -> ToolResult:
        """按席面槽位配餐：槽位并发取候选，再按顺序去重落位。"""
        from .recipe import _load_recipes
        from .registry import get_registry

        reg = get_registry()
        recipes = _load_recipes()
        no_soup = bool(re.search(r"(不要|不带|别|少).{0,4}(汤|汤水|汤汤水水)", query))
        slots = slots[:8]
        fetched = await asyncio.gather(*[
            self._fetch_slot(reg, slot, base, query, no_soup) for slot in slots
        ], return_exceptions=True)
        plan: list[dict] = []
        citations: list[Citation] = []
        used: set[str] = set()
        for slot, cands in zip(slots, fetched, strict=True):
            if isinstance(cands, BaseException):
                cands = []
            pick = next((d for d in cands if d.get("name") not in used), None)
            if pick:
                used.add(str(pick.get("name")))
                r = recipes.get(str(pick.get("dish_id"))) or {}
                citations.append(Citation(dish_id=str(pick.get("dish_id")),
                                          display_name=str(pick.get("name")),
                                          source_path=str(r.get("source_path") or "")))
            plan.append({"slot": f"s{len(plan)}", "goal": str(slot.get("goal") or ""),
                         "dish": pick, "status": "done" if pick else "failed"})
        filled = sum(1 for p in plan if p["status"] == "done")
        return ToolResult(ok=True, citations=citations,
                          data={"plan": plan, "filled": filled, "total": len(plan),
                                "degraded": filled < len(plan)},
                          trace={"slots": len(plan), "filled": filled,
                                 "parallel_slots": True})
