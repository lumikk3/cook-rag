"""检索评估（规格 15.1 / T4 验收）：Recall@5 / Recall@20 / MRR / 空结果率。

DECISION: 评估集 queries_150.json 由规则模板生成（离线无 LLM），仅作冒烟。
真实指标须替换为 LLM 标注集后重跑。fake embedder 时 Recall 偏低，记为 degraded。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from ..common.logging import get_logger
from ..retrieval.pipeline import RetrievalResult, get_pipeline
from ..settings import get_settings

log = get_logger("eval.retrieval")


def _load_cases(path: Path, limit: int | None) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    return cases[:limit] if limit else cases


def _metrics(results: list[tuple[dict, RetrievalResult]]) -> dict:
    n = len(results) or 1
    r5 = r20 = empty = 0
    mrr = 0.0
    for _, res in results:
        ids = []
        for h in res.hits:
            if h.dish_id not in ids:
                ids.append(h.dish_id)
        if not ids:
            empty += 1
    for case, res in results:
        gold = case["gold_dish_id"]
        ids = []
        for h in res.hits:
            if h.dish_id not in ids:
                ids.append(h.dish_id)
        if gold in ids[:5]:
            r5 += 1
        if gold in ids[:20]:
            r20 += 1
        if gold in ids:
            mrr += 1.0 / (ids.index(gold) + 1)
    return {
        "n": len(results),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_20": round(r20 / n, 4),
        "mrr": round(mrr / n, 4),
        "empty_rate": round(empty / n, 4),
    }


async def run(limit: int | None = None) -> dict:
    s = get_settings()
    cases = _load_cases(s.data_dir / "eval" / "queries_150.json", limit)
    pipe = get_pipeline(s)
    out: list[tuple[dict, RetrievalResult]] = []
    t0 = time.perf_counter()
    for case in cases:
        try:
            res = await pipe.retrieve(case["query"])
        except Exception as exc:  # noqa: BLE001
            log.warning("retrieval_eval_query_failed", q=case["query"][:20], err=str(exc))
            res = RetrievalResult(hits=[])
        out.append((case, res))
    await pipe.aclose()
    metrics = _metrics(out)
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
    metrics["degraded"] = bool(s.offline_mode) or any(
        not r.hits for _, r in out[:3])
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    m = asyncio.run(run(args.limit))
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
