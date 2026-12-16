"""ColBERT A/B：同一批样本，开 / 关词级晚交互各跑一次，对比召回与延迟。

为什么不用 `run_eval --only retrieval` 做 A/B：那边按 `kind` 分层抽样 30 条，
12 条 `complex` 经常抽不到，而 colbert 只对复杂问句生效——抽样一换，结论就随机。
这里**固定取全部 complex 样本 + 30 条普通样本**，两次跑的是同一批。

用法：`python scripts/ab_colbert.py`
准入（方案 2.6）：复杂子集 R@5 +≥3pt 或 MRR +≥0.02，且 p95 延迟增量 <150ms。
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.agentic.router import complexity, plan_channels  # noqa: E402
from cookrag.eval import suites as S  # noqa: E402
from cookrag.intent.classifier import _extract_entities, _load_dish_names, classify_rule  # noqa: E402
from cookrag.intent.fasttext_model import predict  # noqa: E402
from cookrag.intent.lexicon import infer_categories  # noqa: E402
from cookrag.tools.recipe import SearchRecipesTool  # noqa: E402
from cookrag.tools.registry import make_filters  # noqa: E402

OUT = REPO / "reports" / "eval" / "ab_colbert"


def pick_cases() -> list[dict]:
    rows = S.load_rows("golden_retrieval.jsonl")
    complex_rows = [r for r in rows if r.get("kind") == "complex"]
    others = [r for r in rows if r.get("kind") != "complex" and r["answerable"]]
    random.Random(20261215).shuffle(others)
    return complex_rows + others[:30]


async def one_pass(cases: list[dict], flag: str) -> dict:
    os.environ["COLBERT_ENABLED"] = flag
    tool = SearchRecipesTool()
    meta = S._recipe_meta()
    names = _load_dish_names()
    hit5, hit10, mrr, lat = [], [], [], []
    per_case: list[dict] = []
    for c in cases:
        ent = _extract_entities(c["query"], names)
        cats = infer_categories(c["query"])
        f = make_filters(ent, cats)
        label, conf, margin, _ = predict(c["query"])
        intent = label or classify_rule(c["query"], names).type.value
        n_con = sum(1 for v in (bool(ent.ingredients), bool(ent.exclusions),
                                ent.servings is not None, ent.time_limit is not None,
                                bool(ent.flavor)) if v)
        c_score, _ = complexity(c["query"], conf=conf, constraints=n_con)
        plan = plan_channels(intent, uncertain=bool(conf < 0.55 or margin < 0.15),
                             has_dish=bool(ent.dish_name),
                             has_ingredients=bool(f.include_ingredients),
                             has_entities=bool(f.include_ingredients or f.tools),
                             complexity_score=c_score, query=c["query"])
        t0 = time.perf_counter()
        res = await tool.run(c["query"], filters=f, top_k=10,
                             include_knowledge=(intent == "knowledge_query"),
                             channels=plan.channels)
        ms = (time.perf_counter() - t0) * 1000
        ranked = [d["dish_id"] for d in (res.data or [])]
        h5 = S._retrieval_hit(c, ranked, meta, k=5)
        h10 = S._retrieval_hit(c, ranked, meta, k=10)
        rank = next((i for i, d in enumerate(ranked[:10], 1)
                     if S._retrieval_hit(c, [d], meta, k=1)), None)
        hit5.append(1.0 if h5 else 0.0)
        hit10.append(1.0 if h10 else 0.0)
        mrr.append(1.0 / rank if rank else 0.0)
        lat.append(ms)
        if "colbert" in plan.channels:
            per_case.append({"query": c["query"], "kind": c.get("kind"), "hit5": h5,
                             "rank": rank, "ms": round(ms, 1)})

    lat_sorted = sorted(lat)
    p95 = lat_sorted[max(0, int(len(lat_sorted) * 0.95) - 1)]

    def _on(subset: str) -> tuple[float, float, float]:
        idx = [i for i, c in enumerate(cases) if c.get("kind") == subset]
        if not idx:
            return 0.0, 0.0, 0.0
        return (sum(hit5[i] for i in idx) / len(idx),
                sum(hit10[i] for i in idx) / len(idx),
                sum(mrr[i] for i in idx) / len(idx))

    cx5, cx10, cxm = _on("complex")
    return {"flag": flag, "n": len(cases),
            "recall_at_5": round(sum(hit5) / len(hit5), 4),
            "recall_at_10": round(sum(hit10) / len(hit10), 4),
            "mrr": round(sum(mrr) / len(mrr), 4),
            "p95_latency_ms": round(p95, 1),
            "complex_recall_at_5": round(cx5, 4),
            "complex_recall_at_10": round(cx10, 4),
            "complex_mrr": round(cxm, 4),
            "complex_cases": per_case}


async def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pick_cases()
    print(f"样本 {len(cases)} 条（complex {sum(1 for c in cases if c.get('kind') == 'complex')} + 普通）",
          flush=True)
    off = await one_pass(cases, "0")
    on = await one_pass(cases, "1")
    for r in (off, on):
        (OUT / f"retrieval_{'on' if r['flag'] == '1' else 'off'}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")

    keys = ["recall_at_5", "recall_at_10", "mrr", "complex_recall_at_5",
            "complex_recall_at_10", "complex_mrr", "p95_latency_ms"]
    lines = ["# ColBERT A/B（检索维度）", "",
             f"样本：{off['n']} 条（complex "
             f"{sum(1 for c in cases if c.get('kind') == 'complex')} 条 + 普通 30 条）", "",
             "| 指标 | 关闭 | 开启 | Δ |", "|---|---|---|---|"]
    for k in keys:
        lines.append(f"| {k} | {off[k]} | {on[k]} | {round(on[k] - off[k], 4):+} |")
    r5 = on["complex_recall_at_5"] - off["complex_recall_at_5"]
    mrr = on["complex_mrr"] - off["complex_mrr"]
    lat = on["p95_latency_ms"] - off["p95_latency_ms"]
    saturated = off["complex_recall_at_5"] >= 0.999 and on["complex_recall_at_5"] >= 0.999
    # 饱和时判定不了增益，不算准入（退出码 2 提示本次结论无效）
    admitted = (not saturated) and (r5 >= 0.03 or mrr >= 0.02) and lat < 150
    if saturated:
        verdict = ("**样本饱和（关掉也能 R@5=1.0），本次 A/B 判定不了增益**；"
                   "增益要靠更难的样本，延时要按 单次 query 编码 ~0.4s 计")
    elif admitted:
        verdict = "**达到准入，可默认开启**"
    else:
        verdict = "**未达准入，按方案保留代码、默认关**"
    lines += ["", f"结论：复杂子集 R@5 {r5:+.4f}、MRR {mrr:+.4f}、p95 延迟 {lat:+.1f}ms → "
                  f"{verdict}"]
    (OUT / "ab_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if admitted else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
