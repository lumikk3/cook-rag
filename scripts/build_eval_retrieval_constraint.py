"""把图通道的约束类样本（含 A 不含 B）补进检索评估集。

为什么单独做这一步：原来的 golden_retrieval 全是「菜名 + 怎么做」，
语义检索天然拿满，检索维度看不出图的价值；而「含 A 不含 B」正是图能赢、
纯向量容易错的题型。这里从 golden_graph.jsonl 的 constraint 样本平移过来，
把 gold_ids 规范化成 recipes.jsonl 的 key（图数据集里有的只写到目录名）。

用法：
  python scripts/build_eval_retrieval_constraint.py           # 写入 data/eval/golden_retrieval.jsonl
  python scripts/build_eval_retrieval_constraint.py --dry-run # 只打印，不写
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO / "data" / "eval"
KIND = "constraint"
TARGET = 20


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def _recipe_keys() -> dict[str, str]:
    """display key → recipes key；图数据集里有「aquatic/酱炖蟹」这种只到目录的写法。"""
    keys: dict[str, str] = {}
    path = REPO / "data" / "processed" / "recipes.jsonl"
    for r in _load_jsonl(path):
        did = r.get("dish_id") or r.get("id")
        if did:
            keys[did] = did
    return keys


def _canonical(gold: str, keys: dict[str, str]) -> str | None:
    if gold in keys:
        return gold
    for k in keys:
        if k.startswith(gold + "/"):
            return k
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    keys = _recipe_keys()
    graph_cases = [c for c in _load_jsonl(EVAL_DIR / "golden_graph.jsonl")
                   if c.get("kind") == KIND][:TARGET]
    rows = _load_jsonl(EVAL_DIR / "golden_retrieval.jsonl")
    kept = [r for r in rows if r.get("kind") != KIND]   # 幂等：先摘掉旧的
    seen = {r["query"] for r in kept}

    added, dropped = [], 0
    for c in graph_cases:
        if c["query"] in seen:
            continue
        seen.add(c["query"])
        gold = [_canonical(g, keys) for g in (c.get("gold_ids") or [])]
        gold = [g for g in gold if g]
        if not gold:
            dropped += 1
            continue
        added.append({
            "query": c["query"],
            "gold_ids": gold[:8],
            "answerable": True,
            "difficulty": "hard",
            "kind": KIND,
            "note": "图通道约束样本：含 A 不含 B",
        })

    out = kept + added
    print(f"[constraint] 图数据集 {len(graph_cases)} 条 → 新增 {len(added)} 条"
          f"（丢弃 {dropped}，跳过重复 {len(graph_cases) - len(added) - dropped}）")
    print(f"[constraint] golden_retrieval: {len(rows)} → {len(out)} 条")
    if added:
        print("[constraint] 示例：" + json.dumps(added[0], ensure_ascii=False)[:180])
    if not args.dry_run:
        _dump_jsonl(EVAL_DIR / "golden_retrieval.jsonl", out)
        print("[constraint] 已写入 data/eval/golden_retrieval.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
