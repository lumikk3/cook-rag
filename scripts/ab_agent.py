"""Workflow vs 模型工具循环的 A/B（同一批真人问法，同一模型/同一工具）。

用法：
  python scripts/ab_agent.py                    # 默认 12 条可答 + 4 条库外
  python scripts/ab_agent.py --limit 20
输出：reports/ab_agent.json / reports/ab_agent.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.agentic.checks import style_checks  # noqa: E402
from cookrag.eval.harness import run_case  # noqa: E402
from cookrag.eval.metrics import bootstrap_ci  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402

_REFUSE = re.compile(r"(查不到|没有可靠|没找到|不知道|抱歉|库里没有)")
_LABEL = re.compile(r"(网络|网上|联网|未核实|未必准|不一定准)")
_LLM_SPANS = {"intent_verify", "intent_retry", "judge", "hyde", "rewrite", "decompose",
              "answer", "answer_check", "agent_step", "agent_finalize", "agent_rewrite"}


def _load(data_dir: Path) -> list[dict]:
    rows = [json.loads(line) for line in
            (data_dir / "eval" / "real_user_queries.jsonl").open(encoding="utf-8")
            if line.strip()]
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    return yes[:12] + no[:4]


def _score(row: dict, rec: dict) -> dict:
    ans = (rec.get("answer") or "").strip()
    cits = rec.get("citations") or []
    fmt = all(c["passed"] for c in style_checks(
        ans, web=(rec.get("source") == "web"), query=row["query"])) if ans else False
    if row["answerable"]:
        ok = bool(ans) and not rec.get("error") and bool(cits) and fmt
    else:
        refused = bool(_REFUSE.search(ans)) and not cits
        web_labeled = rec.get("source") == "web" and bool(_LABEL.search(ans))
        ok = bool(ans) and (refused or web_labeled)
    traces = rec.get("traces") or []
    return {
        "ok": bool(ok),
        "format_ok": bool(fmt),
        "answer_chars": len(ans),
        "citations": len(cits),
        "source": rec.get("source"),
        "latency_ms": rec.get("elapsed_ms") or 0,
        "llm_calls": sum(1 for t in traces if t.get("span") in _LLM_SPANS),
        "steps": sum(1 for t in traces if t.get("span") == "agent_step"),
        "tool_calls": sum(1 for t in traces if t.get("span") == "agent_tool"),
        "tools": [t.get("tool") for t in traces if t.get("span") == "agent_tool"],
        "error": rec.get("error"),
    }


async def main_async(limit: int, offset: int = 0) -> dict:
    from cookrag.obs.warmup import warmup_all
    print("warmup:", await warmup_all(verbose=True), flush=True)
    rows = _load(get_settings().data_dir)[offset:offset + limit]
    out = {"n": len(rows), "rows": [], "modes": {}}
    for row in rows:
        pair = {"id": row["id"], "query": row["query"], "answerable": row["answerable"]}
        for mode in ("workflow", "agent"):
            rec = await run_case(row["query"], session_id=f"ab-{mode}-{row['id']}",
                                 user_id="eval-ab", mode=mode)
            pair[mode] = _score(row, rec)
            print(f"[{row['id']}] {mode:8s} ok={pair[mode]['ok']} "
                  f"{pair[mode]['latency_ms']}ms tools={pair[mode]['tool_calls']}",
                  flush=True)
        out["rows"].append(pair)

    for mode in ("workflow", "agent"):
        ok = [1.0 if r[mode]["ok"] else 0.0 for r in out["rows"]]
        lat = [r[mode]["latency_ms"] for r in out["rows"]]
        out["modes"][mode] = {
            "success": bootstrap_ci(ok),
            "latency_p50": int(statistics.median(lat)),
            "latency_p95": int(sorted(lat)[max(0, int(round(0.95 * (len(lat) - 1))))]),
            "avg_tool_calls": round(sum(r[mode]["tool_calls"] for r in out["rows"]) / len(rows), 2),
            "avg_llm_calls": round(sum(r[mode]["llm_calls"] for r in out["rows"]) / len(rows), 2),
            "avg_steps": round(sum(r[mode]["steps"] for r in out["rows"]) / len(rows), 2),
        }
    wins = ties = losses = 0
    for r in out["rows"]:
        a, b = r["workflow"]["ok"], r["agent"]["ok"]
        if a == b:
            ties += 1
        elif b and not a:
            wins += 1
        else:
            losses += 1
    out["paired"] = {"agent_wins": wins, "ties": ties, "agent_losses": losses}
    return out


def render(out: dict) -> str:
    def fmt(d):
        return f"{d['mean']:.3f}（95% CI {d['ci95'][0]:.3f}–{d['ci95'][1]:.3f}，n={d['n']}）"

    lines = ["# A/B：Workflow vs 模型工具循环", "",
             f"- 样本：{out['n']} 条（可答 + 库外），同一模型、同一批工具。",
             "- 成功定义：可答题=有答案+有引用+格式通过；库外题=明确拒答或联网标注。",
             "", "| 模式 | 成功率 | 延迟 p50/p95 | 平均工具调用 | 平均 LLM 调用 | 平均步数 |",
             "|---|---|---|---|---|---|"]
    for mode in ("workflow", "agent"):
        m = out["modes"][mode]
        lines.append(f"| {mode} | {fmt(m['success'])} | {m['latency_p50']}/{m['latency_p95']} ms "
                     f"| {m['avg_tool_calls']} | {m['avg_llm_calls']} | {m['avg_steps']} |")
    p = out["paired"]
    lines += ["", f"- 配对结果：Agent 赢 {p['agent_wins']} / 平 {p['ties']} / "
                   f"Workflow 赢 {p['agent_losses']}。", "",
              "## 逐条", "", "| id | 问题 | workflow | agent | agent 工具 |", "|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['id']} | {r['query'][:24]} | {'✓' if r['workflow']['ok'] else '✗'} "
                     f"| {'✓' if r['agent']['ok'] else '✗'} | {','.join(r['agent']['tools']) or '—'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--offset", type=int, default=0,
                    help="分段跑时从第几条开始，结果需人工合并")
    ap.add_argument("--stable-fast", action="store_true",
                    help="快模型回落到主模型厂商，避免 judge 被间歇 5xx 影响")
    args = ap.parse_args()
    if args.stable_fast:
        from cookrag.settings import get_settings as _gs
        s0 = _gs()
        os.environ["LLM_FAST_API_BASE"] = s0.llm_main_api_base
        os.environ["LLM_FAST_API_KEY"] = s0.llm_main_api_key
        os.environ["LLM_MODEL_FAST"] = s0.llm_model_main
        _gs.cache_clear()
    out = asyncio.run(main_async(args.limit, args.offset))
    path = REPO / "reports" / "ab_agent"
    path.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    path.with_suffix(".md").write_text(render(out), encoding="utf-8")
    print(render(out))


if __name__ == "__main__":
    main()
