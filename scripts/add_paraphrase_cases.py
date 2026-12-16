"""给检索数据集补一组「同义改写」难样本（paraphrase）。

为什么需要：原数据集里的 explicit 就是菜品原名，字面匹配必然命中，召回恒为 1.0，
这种「送分题」无法发现语义检索变差。这里用同义词替换 + 口语后缀造难句，
金标仍是同一道菜，考的是向量/重排能不能跨过字面差异。

用法：python scripts/add_paraphrase_cases.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "eval" / "golden_retrieval.jsonl"

# 同义替换表：字面不同、语义一致
SYNONYMS = [
    ("西红柿", "番茄"), ("番茄", "西红柿"),
    ("土豆", "马铃薯"), ("马铃薯", "土豆"),
    ("花菜", "菜花"), ("菜花", "花菜"),
    ("豆角", "豇豆"), ("豇豆", "豆角"),
    ("卷心菜", "包菜"), ("包菜", "卷心菜"),
    ("青椒", "柿子椒"), ("柿子椒", "青椒"),
    ("小白菜", "青菜"), ("青菜", "小白菜"),
    ("鸡蛋", "蛋"), ("蛋", "鸡蛋"),
]
SUFFIX = ["咋做", "怎么整", "家常做法", "昨做", "怎么做来着"]


def paraphrase(name: str) -> str | None:
    for a, b in SYNONYMS:
        if a in name:
            return name.replace(a, b, 1)
    return None


def main() -> int:
    rows = [json.loads(line) for line in EVAL.open(encoding="utf-8") if line.strip()]
    existing = {r["query"] for r in rows}
    recipes = [json.loads(line) for line in
               (REPO / "data" / "processed" / "recipes.jsonl").open(encoding="utf-8")]

    # 先按「同义词对」分组，再轮转取，保证难样本覆盖不同食材，而不是清一色鸡蛋
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in recipes:
        if "tips" in (r.get("category") or []):
            continue
        name = r.get("display_name") or ""
        if not name or len(name) > 7:
            continue
        for a, b in SYNONYMS:
            if a in name:
                buckets.setdefault((a, b), []).append(r)
                break

    added: list[dict] = []
    i = 0
    while len(added) < 16 and i < 20:
        progressed = False
        for (a, b), group in buckets.items():
            if i >= len(group):
                continue
            r = group[i]
            name = r["display_name"]
            alt = name.replace(a, b, 1)
            q = f"{alt}{SUFFIX[len(added) % len(SUFFIX)]}"
            if q in existing:
                continue
            existing.add(q)
            added.append({"query": q, "gold_ids": [r["dish_id"]], "answerable": True,
                          "difficulty": "hard", "kind": "paraphrase",
                          "note": f"原菜名：{name}"})
            progressed = True
            if len(added) >= 16:
                break
        if not progressed:
            break
        i += 1

    if not added:
        print("没有新增（可能已存在）")
        return 0
    with EVAL.open("a", encoding="utf-8") as f:
        for row in added:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"新增 {len(added)} 条 paraphrase 难样本：")
    for row in added[:8]:
        print(" ", row["query"], "→", row["gold_ids"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
