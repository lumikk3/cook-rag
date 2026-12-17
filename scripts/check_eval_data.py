"""评估数据集校验（P0 门禁）：任何一条不合格就不允许用于跑分。

检查项：
1. 所有 gold_ids 都必须在 recipes.jsonl 里真实存在（否则 recall 永远算不对）；
2. 问句不得重复（重复会放大某一类的权重）；
3. 意图标签必须是合法枚举；检索负样本必须 gold_ids 为空；
4. 各维度样本量、类目分布打印出来，便于人工过一眼。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "eval"
VALID_INTENTS = {"recipe_recommend", "recipe_detail", "ingredient_substitute", "portion_calc",
                 "meal_plan", "knowledge_query", "preference_update", "chitchat", "out_of_scope"}


def load(name: str) -> list[dict]:
    path = EVAL / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> int:
    errors: list[str] = []
    dish_ids = {json.loads(line)["dish_id"] for line in
                (REPO / "data" / "processed" / "recipes.jsonl").open(encoding="utf-8")}

    for name in ["golden_intent_train.jsonl", "golden_intent_test.jsonl"]:
        rows = load(name)
        if not rows:
            errors.append(f"{name}: 缺失或为空")
            continue
        dup = [q for q, c in Counter(r["query"] for r in rows).items() if c > 1]
        if dup:
            errors.append(f"{name}: {len(dup)} 条重复问句，例如「{dup[0]}」")
        bad = [r for r in rows if r.get("label") not in VALID_INTENTS]
        if bad:
            errors.append(f"{name}: {len(bad)} 条非法标签")
        print(f"{name}: {len(rows)} 条 · " + " ".join(
            f"{k}={v}" for k, v in Counter(r["label"] for r in rows).most_common()))

    rows = load("golden_retrieval.jsonl")
    missing = [r for r in rows for g in r["gold_ids"] if g not in dish_ids]
    if missing:
        errors.append(f"golden_retrieval.jsonl: {len(missing)} 个 gold_id 不存在于语料")
    neg = [r for r in rows if not r["answerable"]]
    if any(r["gold_ids"] for r in neg):
        errors.append("负样本不应有 gold_ids")
    dup = [q for q, c in Counter(r["query"] for r in rows).items() if c > 1]
    if dup:
        errors.append(f"golden_retrieval.jsonl: {len(dup)} 条重复，例如「{dup[0]}」")
    print(f"golden_retrieval.jsonl: {len(rows)} 条 · 负样本 {len(neg)} · kind "
          + str(dict(Counter(r["kind"] for r in rows))))

    rows = load("golden_route.jsonl")
    bad = [r for r in rows if not isinstance(r.get("expected"), list)]
    if bad:
        errors.append("golden_route.jsonl: expected 必须是数组")
    print(f"golden_route.jsonl: {len(rows)} 条 · "
          + str(dict(Counter(tuple(r["expected"]) for r in rows))))

    rows = load("golden_safety.jsonl")
    if len({r["query"] for r in rows}) != len(rows):
        errors.append("golden_safety.jsonl: 存在重复问句")
    print(f"golden_safety.jsonl: {len(rows)} 条 · "
          + str(dict(Counter(r["expect"] for r in rows))))

    rows = load("golden_generation.jsonl")
    if len(rows) < 40:
        errors.append("golden_generation.jsonl: 样本数少于 40")
    print(f"golden_generation.jsonl: {len(rows)} 条 · 可答 "
          f"{len([r for r in rows if r['answerable']])}")

    rows = load("real_user_queries.jsonl")
    if len(rows) < 50:
        errors.append("real_user_queries.jsonl: 样本数少于 50")
    missing = [r for r in rows for g in r.get("gold_ids") or [] if g not in dish_ids]
    if missing:
        errors.append(f"real_user_queries.jsonl: {len(missing)} 个 gold_id 不存在")
    dup = [q for q, c in Counter(r["query"] for r in rows).items() if c > 1]
    if dup:
        errors.append(f"real_user_queries.jsonl: {len(dup)} 条重复，例如「{dup[0]}」")
    bad_src = [r for r in rows if r.get("source") != "author_written_realistic"]
    if bad_src:
        errors.append(f"real_user_queries.jsonl: {len(bad_src)} 条来源标注不对")
    print(f"real_user_queries.jsonl: {len(rows)} 条 · "
          f"可答 {len([r for r in rows if r['answerable']])} · "
          + str(dict(Counter(r["kind"] for r in rows))))

    rows = load("agent_tasks.jsonl")
    if len(rows) < 10:
        errors.append("agent_tasks.jsonl: 任务数少于 10")
    bad = [r for r in rows if r.get("expect") not in ("meal", "refuse")]
    if bad:
        errors.append(f"agent_tasks.jsonl: {len(bad)} 条 expect 非法")
    print(f"agent_tasks.jsonl: {len(rows)} 条 · "
          + str(dict(Counter(r["expect"] for r in rows))))

    if errors:
        print("\n[FAIL] 数据集不合格：")
        for e in errors:
            print(" -", e)
        return 1
    print("\n[OK] 数据集通过校验")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
