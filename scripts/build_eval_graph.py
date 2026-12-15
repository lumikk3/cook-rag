"""生成 golden_graph.jsonl（方案 8.1）：local 20 / constraint 20 / substitute 10 / global 10。

全部从图数据反推，保证 gold 一定在库里、判据可复算（不手写猜）。
用法：python scripts/build_eval_graph.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.graph import schema  # noqa: E402
from cookrag.graph.normalize import norm  # noqa: E402

random.seed(20261215)
DATA = ROOT / "data" / "processed"
OUT = ROOT / "data" / "eval" / "golden_graph.jsonl"

SPICY = {"辣"}


def load_triples() -> list[dict]:
    return [json.loads(l) for l in (DATA / "triples.jsonl").open(encoding="utf-8") if l.strip()]


def main() -> None:
    triples = load_triples()
    uses: dict[str, set[str]] = defaultdict(set)
    flavors: dict[str, set[str]] = defaultdict(set)
    tech: dict[str, set[str]] = defaultdict(set)
    cats: dict[str, str] = {}
    for t in triples:
        rel, h, tl = t["rel_type"], t["head"], t["tail"]
        if rel == schema.USES:
            uses[h].add(tl)
        elif rel == schema.HAS_FLAVOR:
            flavors[h].add(tl)
        elif rel == schema.USES_TECHNIQUE:
            tech[h].add(tl)
        elif rel == schema.BELONGS_TO:
            cats[h] = tl

    # 食材频率：取「常见 + 能区分」的中频食材
    freq: dict[str, int] = defaultdict(int)
    for ings in uses.values():
        for i in ings:
            freq[i] += 1
    common = [i for i, c in freq.items() if 25 <= c <= 250 and 2 <= len(i) <= 4]

    cases: list[dict] = []

    # ---- local 20：从真实菜的用料里取两样 → 交集菜（保证 gold 含该菜）----
    dishes = sorted(uses)
    random.shuffle(dishes)
    # 只取「不太泛用也不太冷门」的食材，太泛（油/盐）交集无区分度
    pickable = {i for i, c in freq.items() if 8 <= c <= 150 and 2 <= len(i) <= 4}
    picked = 0
    for d in dishes:
        if picked >= 20:
            break
        ings = sorted(i for i in uses[d] if i in pickable)
        if len(ings) < 2:
            continue
        random.shuffle(ings)
        for i in range(len(ings)):
            if picked >= 20:
                break
            for j in range(i + 1, len(ings)):
                a, b = ings[i], ings[j]
                if a in b or b in a:
                    continue
                gold = sorted(x for x, got in uses.items() if a in got and b in got)
                if 1 <= len(gold) <= 15:
                    cases.append({"query": f"我有{a}和{b}，能做什么菜",
                                  "kind": "local",
                                  "expect": {"linked": [a, b], "graph_mode": "local",
                                             "include": [a, b], "exclude": []},
                                  "gold_ids": gold[:8], "answerable": True})
                    picked += 1
                    break

    # ---- constraint 20：含 A、不含 B（B 走 USES 边，能真正筛掉一批菜）----
    mid = [i for i, c in freq.items() if 8 <= c <= 120 and 2 <= len(i) <= 4]
    picked = 0
    for d in dishes:
        if picked >= 20:
            break
        ings = sorted(i for i in uses[d] if i in pickable)
        if not ings:
            continue
        a = ings[0]
        all_a = [x for x, got in uses.items() if a in got]
        for e in random.sample(mid, min(len(mid), 40)):
            if e == a or e in a or a in e or e in uses[d]:
                continue
            gold = [x for x in all_a if e not in uses[x]]
            drop = 1 - len(gold) / max(len(all_a), 1)
            if 3 <= len(gold) <= 40 and 0.10 <= drop <= 0.80:
                cases.append({"query": f"有{a}，但不要{e}，能做什么",
                              "kind": "constraint",
                              "expect": {"linked": [a, e], "graph_mode": "local",
                                         "include": [a], "exclude": [e]},
                              "gold_ids": sorted(gold)[:8], "answerable": True})
                picked += 1
                break

    # ---- substitute 10：替代边反查 ----
    subs: dict[str, list[str]] = defaultdict(list)
    for t in triples:
        if t["rel_type"] == schema.SUBSTITUTE_OF:
            subs[t["head"]].append(t["tail"])
    for head, tails in list(subs.items())[:10]:
        cases.append({"query": f"{head}能用什么代替",
                      "kind": "substitute",
                      "expect": {"linked": [head], "graph_mode": "local",
                                 "substitutes": tails},
                      "gold_ids": [], "answerable": True})

    # ---- global 10：品类/场景概览 ----
    globals_ = [
        ("有哪些适合带饭的菜", ["staple", "meat_dish"]),
        ("有什么清淡的汤", ["soup"]),
        ("想吃点甜口的", ["dessert", "breakfast"]),
        ("有什么适合请客的硬菜", ["meat_dish", "aquatic"]),
        ("想喝点汤，有什么推荐", ["soup"]),
        ("有什么简单的素菜", ["vegetable_dish"]),
        ("早餐能做什么", ["breakfast"]),
        ("有什么下饭的菜", ["meat_dish", "vegetable_dish"]),
        ("有什么清爽的素菜", ["vegetable_dish"]),
        ("想吃面食，有什么", ["staple"]),
    ]
    for q, want in globals_:
        gold = sorted(d for d, c in cats.items() if c in want)
        random.shuffle(gold)
        cases.append({"query": q, "kind": "global",
                      "expect": {"linked": [], "graph_mode": "global",
                                 "categories": want},
                      "gold_ids": gold[:10], "answerable": True})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases), encoding="utf-8")
    kinds = defaultdict(int)
    for c in cases:
        kinds[c["kind"]] += 1
    print(f"写出 {len(cases)} 条 → {OUT}；{dict(kinds)}")


if __name__ == "__main__":
    main()