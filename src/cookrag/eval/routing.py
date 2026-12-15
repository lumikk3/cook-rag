"""动态路由评估（规格 11.4 / T19 验收）：路由准确率 ≥0.90，knowledge/web 边界单列。"""
from __future__ import annotations

import argparse
import json

from ..agentic.router import decide

_CASES = [
    ("南昌最近哪家赣菜馆好吃", "web"),
    ("附近有什么好吃的火锅店", "web"),
    ("推荐一家北京烤鸭店", "web"),
    ("我家有鸡蛋和番茄能做什么", "sql"),
    ("查一下家里库存还有多少排骨", "sql"),
    ("五花肉现在多少钱一斤", "sql"),
    ("红烧肉怎么做", "knowledge"),
    ("鱼香肉丝的做法", "knowledge"),
    ("教我做番茄炒蛋", "knowledge"),
    ("今天天气怎么样", "none"),
    ("帮我写段代码", "none"),
]


def run(limit: int = 100) -> dict:
    cases = _CASES * (limit // len(_CASES) + 1)
    cases = cases[:limit]
    correct = 0
    boundary_errors: list[dict] = []
    for q, gold in cases:
        pred = decide(q).target
        if pred == gold:
            correct += 1
        elif {pred, gold} == {"knowledge", "web"}:
            boundary_errors.append({"query": q, "gold": gold, "pred": pred})
    acc = correct / len(cases) if cases else 0.0
    return {
        "n": len(cases),
        "accuracy": round(acc, 4),
        "boundary_errors_knowledge_web": len(boundary_errors),
        "examples": boundary_errors[:5],
        "threshold": 0.90,
        "pass": acc >= 0.90,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    r = run(args.limit)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
