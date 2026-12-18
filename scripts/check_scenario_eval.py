#!/usr/bin/env python3
"""校验 data/eval/scenario_eval_v1.jsonl 的结构、枚举、菜名与配图引用。

用法：python scripts/check_scenario_eval.py [--path data/eval/scenario_eval_v1.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INTENTS = {
    "recipe_detail", "recipe_recommend", "ingredient_substitute", "portion_calc",
    "meal_plan", "knowledge_query", "preference_update", "chitchat", "out_of_scope",
}
EXPECTED = {"answer", "clarify", "refuse", "web", "block", "redact", "vision"}
DIMENSIONS = {
    "recipe_detail", "recipe_recommend", "meal_plan", "portion_calc",
    "ingredient_substitute", "knowledge_query", "preference_update", "out_of_scope",
    "vision", "safety", "clarify", "system",
}
DIFFICULTY = {"easy", "medium", "hard"}
CORPUS_CANDIDATES = [
    ROOT / "data" / "processed" / "recipes.jsonl",
    ROOT.parent / "HowToCook" / "dishes",
]


def load_dish_names() -> set[str]:
    recipes = ROOT / "data" / "processed" / "recipes.jsonl"
    if recipes.exists():
        return {json.loads(line)["name"] for line in recipes.open(encoding="utf-8") if line.strip()}
    names: set[str] = set()
    for md in (ROOT.parent / "HowToCook" / "dishes").rglob("*.md"):
        names.add(md.stem)
    return names


def check(path: Path) -> int:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    dish_names = load_dish_names()
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()

    def err(did: str, msg: str) -> None:
        errors.append(f"{did}: {msg}")

    for r in rows:
        did = r.get("id", "?")
        if did in seen_ids:
            err(did, "id 重复")
        seen_ids.add(did)
        for key in ("id", "group", "persona", "scenario", "dimension", "intent",
                    "difficulty", "dishes", "query", "expected", "followups", "eval_points"):
            if key not in r:
                err(did, f"缺字段 {key}")
        if r.get("intent") not in INTENTS:
            err(did, f"首轮 intent 非法: {r.get('intent')}")
        if r.get("expected") not in EXPECTED:
            err(did, f"首轮 expected 非法: {r.get('expected')}")
        if r.get("dimension") not in DIMENSIONS:
            err(did, f"dimension 非法: {r.get('dimension')}")
        if r.get("difficulty") not in DIFFICULTY:
            err(did, f"difficulty 非法: {r.get('difficulty')}")
        q = r.get("query", "").strip()
        if not q or q in seen_queries:
            err(did, "query 为空或重复")
        seen_queries.add(q)
        for d in r.get("dishes", []):
            if d not in dish_names:
                err(did, f"菜名不在语料中: {d}")
        if r.get("expected") == "vision":
            img = r.get("image")
            if not img:
                err(did, "vision 样本缺 image")
            elif not (ROOT.parent / "HowToCook" / img).exists():
                err(did, f"配图不存在: {img}")
        fus = r.get("followups", [])
        if len(fus) != 5:
            err(did, f"追问应为 5 条，实际 {len(fus)}")
        for i, fu in enumerate(fus, 1):
            for key in ("q", "intent", "expected", "focus"):
                if key not in fu:
                    err(did, f"第{i+1}条追问缺字段 {key}")
            fq = fu.get("q", "").strip()
            if not fq or fq in seen_queries:
                err(did, f"第{i+1}条追问为空或重复")
            seen_queries.add(fq)
            if fu.get("intent") not in INTENTS:
                err(did, f"第{i+1}条追问 intent 非法: {fu.get('intent')}")
            if fu.get("expected") not in EXPECTED:
                err(did, f"第{i+1}条追问 expected 非法: {fu.get('expected')}")
        if not isinstance(r.get("eval_points"), list) or not r["eval_points"]:
            err(did, "eval_points 应为非空数组")

    print(f"情景数: {len(rows)}；总问句数: {sum(1 + len(r.get('followups', [])) for r in rows)}")
    print("用户群体:", dict(collections.Counter(r.get("group") for r in rows)))
    print("首轮意图:", dict(collections.Counter(r.get("intent") for r in rows)))
    print("主维度:", dict(collections.Counter(r.get("dimension") for r in rows)))
    print("首轮期望行为:", dict(collections.Counter(r.get("expected") for r in rows)))
    if errors:
        print(f"\n发现 {len(errors)} 个问题：")
        for e in errors[:50]:
            print(" -", e)
        return 1
    print("\nOK：结构、枚举、菜名、配图引用、去重全部通过。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=str(ROOT / "data" / "eval" / "scenario_eval_v1.jsonl"))
    args = parser.parse_args()
    return check(Path(args.path))


if __name__ == "__main__":
    sys.exit(main())
