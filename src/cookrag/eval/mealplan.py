"""配餐评估（规格 8 / T10 验收）：three_dish_one_soup 用例校验。"""
from __future__ import annotations

import argparse
import asyncio
import json

from ..common.models import Filters
from ..plan.dag import MealPlanner
from ..settings import get_settings


async def run(case: str = "three_dish_one_soup") -> dict:
    from ..tools.registry import get_registry
    s = get_settings()
    meals = 4 if case == "three_dish_one_soup" else 3
    planner = MealPlanner()
    nodes = planner.build(days=1, meals=meals)
    reg = get_registry()

    async def _search(query: str, filters: Filters, top_k: int):
        return await reg.call("search_recipes", query=query, filters=filters, top_k=top_k)

    executed = await planner.execute(nodes, Filters(), _search)
    summary = executed[0] if executed else {}
    plan = summary.get("plan", []) if isinstance(summary, dict) else []
    slots = [r["dish"] for r in plan if isinstance(r, dict) and r.get("dish")]
    dish_ids = [d.get("dish_id") for d in slots if isinstance(d, dict)]
    return {
        "case": case,
        "n_slots": len(slots),
        "has_three_dishes": len(slots) >= 3,
        "no_duplicate_dish": len(set(dish_ids)) == len(dish_ids),
        "degraded": s.offline_mode or bool(summary.get("degraded", False)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="three_dish_one_soup")
    args = ap.parse_args()
    r = asyncio.run(run(args.case))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    ok = r["has_three_dishes"] and r["no_duplicate_dish"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
