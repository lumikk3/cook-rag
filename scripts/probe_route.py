"""路由探针：单条问句看意图 / 复杂度 / 通道，排查路由指标掉的到底哪一环。"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cookrag.agentic.router import complexity, plan_channels  # noqa: E402
from cookrag.intent.classifier import IntentRouter  # noqa: E402


async def main(qs: list[str]) -> None:
    r = IntentRouter()
    for q in qs:
        res = await r.route(q, verify=False)
        ent = res.entities
        n = sum(1 for v in (bool(ent.ingredients), bool(ent.exclusions),
                            ent.servings is not None, ent.time_limit is not None,
                            bool(ent.flavor)) if v)
        cs, why = complexity(q, conf=res.confidence, constraints=n)
        plan = plan_channels("out_of_scope" if res.unclear else res.type.value,
                             uncertain=bool(res.confidence < 0.55 or res.unclear),
                             has_dish=bool(ent.dish_name),
                             has_ingredients=bool(ent.ingredients),
                             has_entities=bool(ent.ingredients),
                             complexity_score=cs, query=q)
        print(json.dumps({"q": q, "intent": res.type.value, "conf": round(res.confidence, 3),
                          "dish": ent.dish_name, "ing": list(ent.ingredients or []),
                          "complexity": cs, "why": why, "channels": plan.channels},
                         ensure_ascii=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = ["黄焖鸡怎么做才不腥，焯水那一步和直接下锅比有什么区别，还有别的去腥办法吗",
                "蚝油没有了拿什么替",
                "冷吃兔怎么做"]
    asyncio.run(main(args))
