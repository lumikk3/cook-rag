"""ReAct 单步循环 CLI（规格 12.2 / T6 验收）：thought → action → observation → answer。

DECISION: 离线模式用规则选工具（无 LLM 推理），仍按 thought/action/observation
三段打印，保证验收命令 `python -m cookrag.react --query "..."` 可跑通。
"""
from __future__ import annotations

import argparse
import asyncio
import json

from .common.models import IntentType
from .intent.classifier import IntentRouter
from .orchestrator.render import render_answer
from .tools.registry import get_registry, make_filters

STEPS_MAX = 4


async def react(query: str) -> dict:
    router = IntentRouter()
    tools = get_registry()
    intent = await router.route(query)
    trace: list[dict] = []
    trace.append({"step": "thought",
                  "text": f"识别意图={intent.type.value}，实体={intent.entities.model_dump()}"})

    action = _choose_action(intent)
    trace.append({"step": "action", "tool": action["tool"], "args": action["args"]})

    res = await tools.call(action["tool"], **action["args"])
    obs = res.message or json.dumps(res.data, ensure_ascii=False)[:300]
    trace.append({"step": "observation", "ok": res.ok, "snippet": obs})

    answer = render_answer(intent, [res], query)
    citations = [c.model_dump() for c in res.citations]
    trace.append({"step": "answer", "text": answer, "citations": citations})
    return {"trace": trace, "steps": len(trace), "degraded": not res.ok}


def _choose_action(intent) -> dict:
    ent = intent.entities
    if intent.type == IntentType.RECIPE_DETAIL and ent.dish_name:
        from .orchestrator.orchestrator import _resolve_dish_ids
        matches = _resolve_dish_ids(ent.dish_name)
        did = matches[0]["dish_id"] if matches else ""
        return {"tool": "get_recipe_by_id", "args": {"dish_id": did}}
    if intent.type == IntentType.PORTION_CALC and ent.dish_name and ent.servings:
        from .orchestrator.orchestrator import _resolve_dish_ids
        matches = _resolve_dish_ids(ent.dish_name)
        did = matches[0]["dish_id"] if matches else ""
        return {"tool": "calc_portion", "args": {"dish_id": did, "servings": ent.servings}}
    if intent.type == IntentType.INGREDIENT_SUBSTITUTE:
        ing = ent.ingredients[0] if ent.ingredients else "料酒"
        return {"tool": "list_substitutes", "args": {"ingredient": ing}}
    if intent.type == IntentType.MEAL_PLAN:
        return {"tool": "meal_plan", "args": {"days": 1, "meals": 3,
                                                "filters": make_filters(ent)}}
    return {"tool": "search_recipes",
            "args": {"query": "", "filters": make_filters(ent), "top_k": 5}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    args = ap.parse_args()
    out = asyncio.run(react(args.query))
    for step in out["trace"]:
        print(f"[{step['step']}] {json.dumps(step, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
