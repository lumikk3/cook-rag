"""配餐 DAG 调度（规格书 T10 / 12.3）：餐次节点互不依赖，并发检索；失败节点降级留空。"""
from __future__ import annotations

import asyncio

from ..common.logging import get_logger
from ..common.models import Filters, PlanStep
from ..settings import get_settings

log = get_logger("plan")

_MEAL_NAMES = ["早餐", "午餐", "晚餐"]


def meal_name(idx: int) -> str:
    return _MEAL_NAMES[idx] if idx < len(_MEAL_NAMES) else f"加餐{idx - 2}"


class MealPlanner:
    def __init__(self) -> None:
        c = get_settings().app_cfg.get("concurrency", {})
        self.max_parallel = int(c.get("max_parallel_tools", 4))
        self.max_nodes = int(c.get("max_dag_nodes", 10))

    def build(self, days: int = 1, meals: int = 3) -> list[PlanStep]:
        nodes: list[PlanStep] = []
        for d in range(max(1, days)):
            for m in range(max(1, meals)):
                nodes.append(PlanStep(id=f"d{d}m{m}", goal=f"第{d + 1}天 {meal_name(m)}",
                                      tool="search_recipes"))
        return nodes[: self.max_nodes]

    async def execute(self, nodes: list[PlanStep], filters: Filters,
                      search_fn) -> list[dict]:
        sem = asyncio.Semaphore(self.max_parallel)

        async def run(n: PlanStep) -> dict:
            async with sem:
                try:
                    res = await search_fn(query=n.goal, filters=filters, top_k=1)
                    data = res.data if hasattr(res, "data") else res
                    pick = (data[0] if isinstance(data, list) and data else None)
                    return {"slot": n.id, "goal": n.goal,
                            "dish": pick, "status": "done" if pick else "failed"}
                except Exception as exc:  # noqa: BLE001
                    log.warning("meal_slot_failed_degraded", slot=n.id, error=str(exc))
                    return {"slot": n.id, "goal": n.goal, "dish": None,
                            "status": "failed", "reason": str(exc)[:80]}

        results = await asyncio.gather(*[run(n) for n in nodes])
        ok = [r for r in results if r["status"] == "done"]
        # 部分重规划：失败节点降级留空，不阻塞已成功的餐次（规格 12.3）
        return [{"plan": results, "filled": len(ok), "total": len(results),
                 "degraded": len(ok) < len(results)}]
