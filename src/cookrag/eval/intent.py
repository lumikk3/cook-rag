"""意图识别评估（规格 7.4 / T5 验收）：整体准确率 + 混淆矩阵，阈值 0.88。"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from ..intent.classifier import _load_dish_names, classify_full
from ..settings import get_settings


def _load(path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run(limit: int | None = None) -> dict:
    s = get_settings()
    cases = _load(s.data_dir / "eval" / "intent_900.jsonl")
    if limit:
        cases = cases[:limit]
    names = _load_dish_names()
    labels = ["recipe_recommend", "recipe_detail", "ingredient_substitute",
              "portion_calc", "meal_plan", "knowledge_query",
              "preference_update", "chitchat", "out_of_scope"]
    confusion: dict[str, Counter] = {lab: Counter() for lab in labels}
    correct = 0
    for c in cases:
        pred = classify_full(c["query"], names).type.value
        confusion[c["label"]][pred] += 1
        if pred == c["label"]:
            correct += 1
    acc = correct / len(cases) if cases else 0.0
    return {
        "n": len(cases),
        "accuracy": round(acc, 4),
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "threshold": 0.88,
        "pass": acc >= 0.88,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    r = run(args.limit)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
