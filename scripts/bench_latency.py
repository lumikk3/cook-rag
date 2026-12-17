"""端到端延迟基准：预热后测 p50/p95 与各阶段耗时，避免把冷启动算进用户请求。

用法：
  python scripts/bench_latency.py                 # 默认 10 条
  python scripts/bench_latency.py --n 20 --mode agent
输出：reports/latency_<mode>.json / .md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval.harness import run_case  # noqa: E402
from cookrag.eval.metrics import pct, stage_breakdown  # noqa: E402
from cookrag.obs.warmup import warmup_all  # noqa: E402

QUERIES = [
    "红烧肉怎么做",
    "西红柿炒鸡蛋怎么做",
    "两个人吃，一荤一素，半小时内，不要辣",
    "家里有鸡蛋和西红柿，想做个简单的菜",
    "空气炸锅需要预热吗",
    "三菜一汤，四个人，45 分钟内",
    "凉拌黄瓜怎么拌才脆",
    "给老人做，软烂一点，少盐",
    "韩式炸鸡怎么做",
    "微波炉加热鸡蛋为什么会炸",
]


async def main_async(n: int, mode: str | None) -> dict:
    print("warmup:", await warmup_all(verbose=True), flush=True)
    rows: list[dict] = []
    records: list[dict] = []
    for q in QUERIES[:n]:
        rec = await run_case(q, session_id=f"bench-{mode or 'default'}-{len(rows)}",
                             user_id="bench", mode=mode)
        records.append(rec)
        traces = rec.get("traces") or []
        rows.append({
            "query": q,
            "elapsed_ms": rec.get("elapsed_ms") or 0,
            "answer_chars": len(rec.get("answer") or ""),
            "citations": len(rec.get("citations") or []),
            "agent_steps": sum(1 for t in traces if t.get("span") == "agent_step"),
            "tool_calls": sum(1 for t in traces if t.get("span") == "agent_tool"),
            "error": rec.get("error"),
        })
        print(f"{rows[-1]['elapsed_ms']}ms  {q}", flush=True)
    ms = [r["elapsed_ms"] for r in rows]
    return {
        "mode": mode or "default",
        "n": len(rows),
        "p50_ms": int(pct(ms, 50)),
        "p90_ms": int(pct(ms, 90)),
        "p95_ms": int(pct(ms, 95)),
        "mean_ms": int(statistics.mean(ms)),
        "max_ms": int(max(ms)),
        "stage_ms": stage_breakdown(records),
        "rows": rows,
    }


def render(out: dict) -> str:
    lines = ["# 端到端延迟（预热后）", "",
             f"- 模式：{out['mode']}；n={out['n']}",
             f"- p50/p90/p95/max = {out['p50_ms']}/{out['p90_ms']}/{out['p95_ms']}/{out['max_ms']} ms",
             f"- 平均 {out['mean_ms']} ms", "",
             "| 问题 | 延迟 ms | 引用数 | agent 步数 | 工具调用 |", "|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['query'][:28]} | {r['elapsed_ms']} | {r['citations']} "
                     f"| {r['agent_steps']} | {r['tool_calls']} |")
    lines += ["", "说明：模型加载/数据库首连已由启动预热移出；剩余耗时主要是上游 LLM 生成。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", choices=["workflow", "agent"], default=None)
    ap.add_argument("--stable-fast", action="store_true",
                    help="快模型回落到主模型厂商，避开评测期间快模型间歇 5xx")
    args = ap.parse_args()
    if args.stable_fast:
        import os

        from cookrag.settings import get_settings as _gs
        s0 = _gs()
        os.environ["LLM_FAST_API_BASE"] = s0.llm_main_api_base
        os.environ["LLM_FAST_API_KEY"] = s0.llm_main_api_key
        os.environ["LLM_MODEL_FAST"] = s0.llm_model_main
        _gs.cache_clear()
    out = asyncio.run(main_async(args.n, args.mode))
    path = REPO / "reports" / f"latency_{out['mode']}"
    path.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    md = render(out)
    path.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
