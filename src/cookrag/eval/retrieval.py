"""检索评估（规格 15.1 / T4 验收）：Recall@5 / Recall@20 / MRR / 空结果率。

DECISION: 评估集从 legacy 的 `queries_150.json`（JSON 数组、单 gold 字段
`gold_dish_id`）换成现行 `golden_retrieval.jsonl`（JSONL、多 gold 列表
`gold_ids`、带 `answerable` 负样本）。原文件只被挪到 `data/eval/legacy/`，
这里不再读它——本入口是独立冒烟脚本（suites.run_retrieval 才是正式口径）。
负样本没有 gold，只计入空结果率，不进召回/MRR 分母，否则会被稀释成假高分。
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
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases[:limit] if limit else cases


def _gold_ids(case: dict) -> list[str]:
    """现行数据是 `gold_ids` 列表；兼容旧的单值 `gold_dish_id`。"""
    g = case.get("gold_ids")
    if isinstance(g, list):
        return [x for x in g if x]
    if g:
        return [g]
    old = case.get("gold_dish_id")
    return [old] if old else []


def _dedup_ids(res: RetrievalResult) -> list[str]:
    ids: list[str] = []
    for h in res.hits:
        if h.dish_id not in ids:
            ids.append(h.dish_id)
    return ids


def _metrics(results: list[tuple[dict, RetrievalResult]]) -> dict:
    scored = [(c, r) for c, r in results if _gold_ids(c)]
    n = len(scored) or 1
    r5 = r20 = empty = 0
    mrr = 0.0
    for _, res in results:
        if not _dedup_ids(res):
            empty += 1
    for case, res in scored:
        gold = set(_gold_ids(case))
        ids = _dedup_ids(res)
        if gold & set(ids[:5]):
            r5 += 1
        if gold & set(ids[:20]):
            r20 += 1
        for i, did in enumerate(ids, 1):
            if did in gold:
                mrr += 1.0 / i
                break
    return {
        "n": len(results),
        "n_gold": len(scored),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_20": round(r20 / n, 4),
        "mrr": round(mrr / n, 4),
        "empty_rate": round(empty / (len(results) or 1), 4),
    }


async def run(limit: int | None = None) -> dict:
    s = get_settings()
    cases = _load_cases(s.data_dir / "eval" / "golden_retrieval.jsonl", limit)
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
