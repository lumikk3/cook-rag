"""改写评估（规格 11.2 / T18 验收）：改写采纳率与回退率，分解后 Recall 可见。

DECISION: 离线用本地 chunks.jsonl 子串命中数近似召回量，代理判断 should_adopt；
真实采纳率需上联检索管道重测。
"""
from __future__ import annotations

import argparse
import asyncio
import json

from ..agentic.decompose import decompose, should_decompose
from ..agentic.rewrite import rewrite, should_adopt, should_rewrite
from ..settings import get_settings


def _load_text_cache() -> dict[str, str]:
    out: dict[str, str] = {}
    path = get_settings().processed_dir / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(c["dish_id"], c.get("text", ""))
    return out


def _count_hits(query: str, cache: dict[str, str]) -> int:
    return sum(1 for text in cache.values() if query[:8] in text)


async def run(limit: int = 60) -> dict:
    s = get_settings()
    # DECISION: legacy 的 queries_150.json 已弃用，改读现行 golden_retrieval.jsonl
    # （只需 query 字段，字段结构兼容）；本入口为独立冒烟脚本，不进报告计算。
    cases = [json.loads(line) for line in
             (s.data_dir / "eval" / "golden_retrieval.jsonl").open(encoding="utf-8")
             if line.strip()][:limit]
    cache = _load_text_cache()
    adopted = fallback = decomposed = 0
    for c in cases:
        q = c["query"]
        if should_decompose(q):
            sub = decompose(q)
            if sub:
                decomposed += 1
                continue
        trigger, _ = should_rewrite(q)
        if not trigger:
            continue
        cands = rewrite(q)
        if not cands:
            continue
        orig = _count_hits(q, cache)
        best_rew = max((_count_hits(cand, cache) for cand in cands), default=0)
        if should_adopt(orig, best_rew):
            adopted += 1
        else:
            fallback += 1
    n = len(cases) or 1
    return {
        "n": len(cases),
        "rewrite_adopt_rate": round(adopted / n, 4),
        "rewrite_fallback_rate": round(fallback / n, 4),
        "decomposed": decomposed,
        "degraded": s.offline_mode,
        "note": "命中数用本地子串近似，真实采纳率需上联检索管道",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()
    r = asyncio.run(run(args.limit))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
