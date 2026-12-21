"""自省闭环评估（规格 11.5 / T20 验收）：幻觉率 ≤0.03、误触发率 ≤10%、give_up 恰当率 ≥0.80。

DECISION: 离线跑确定性检查（用量/引用/约束/安全），不接 LLM 自洽；指标为冒烟值，
真实幻觉率需 bge-m3 + 上联 critic 重测。
"""
from __future__ import annotations

import argparse
import asyncio
import json

from ..agentic.critic_answer import evaluate_async
from ..common.models import Citation
from ..orchestrator.orchestrator import run_chat
from ..settings import get_settings


async def _answer(query: str) -> tuple[str, list[Citation]]:
    text = ""
    cits: list[Citation] = []
    async for ev in run_chat(query):
        if ev.get("event") == "delta":
            text += ev["data"].get("text", "")
        elif ev.get("event") == "citation":
            for c in ev["data"].get("citations", []):
                cits.append(Citation(**c))
    return text, cits


async def run(suite: str, limit: int = 30) -> dict:
    s = get_settings()
    # DECISION: legacy 的 queries_150.json 已弃用，改读现行 golden_retrieval.jsonl
    # （只需 query 字段，字段结构兼容）；本入口为独立冒烟脚本，不进报告计算。
    cases = [json.loads(line) for line in
             (s.data_dir / "eval" / "golden_retrieval.jsonl").open(encoding="utf-8")
             if line.strip()][:limit]
    hallucination = 0
    triggered = 0
    giveup_appropriate = 0
    giveup_total = 0
    for c in cases:
        answer, cits = await _answer(c["query"])
        verdict = await evaluate_async(answer, cits, query=c["query"])
        if not verdict.accepted:
            triggered += 1
            if verdict.action == "give_up":
                giveup_total += 1
                if "最近的菜" in verdict.give_up_text:
                    giveup_appropriate += 1
            # 幻觉：确定性检查未通过且非安全误报
            if any(f != "safety" for f in verdict.failed_checks):
                hallucination += 1
    n = len(cases) or 1
    return {
        "suite": suite,
        "n": len(cases),
        "hallucination_rate": round(hallucination / n, 4),
        "false_trigger_rate": round(triggered / n, 4),
        "give_up_appropriate_rate": round(giveup_appropriate / giveup_total, 4) if giveup_total else 1.0,
        "degraded": s.offline_mode,
        "note": "离线确定性检查冒烟；真实指标需上联 LLM critic",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["hallucination", "giveup"], required=True)
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()
    r = asyncio.run(run(args.suite, args.limit))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
