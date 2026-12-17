"""多步任务轨迹评测：约束组合 + 工具选择 + 结果是否真的满足约束。

用法：
  python scripts/run_agent_tasks.py                 # 默认 agent 模式
  python scripts/run_agent_tasks.py --mode workflow # 对照
输出：reports/agent_tasks.json / reports/agent_tasks.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval.harness import run_case  # noqa: E402
from cookrag.eval.metrics import bootstrap_ci  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402
from cookrag.tools.recipe import _load_recipes  # noqa: E402

_REFUSE = re.compile(r"(查不到|没有可靠|没找到|不知道|抱歉|库里没有)")
_LABEL = re.compile(r"(网络|网上|联网|未核实|未必准|不一定准)")


def _load_tasks() -> list[dict]:
    path = get_settings().data_dir / "eval" / "agent_tasks.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _cited_recipes(answer: str, citations: list[dict], recipes: dict) -> list[dict]:
    out = []
    for c in citations:
        name = c.get("display_name") or ""
        did = c.get("dish_id") or ""
        if name and name in answer and did in recipes:
            out.append(recipes[did])
    return out


def _check(task: dict, rec: dict, recipes: dict) -> tuple[bool, list[str]]:
    answer = (rec.get("answer") or "").strip()
    cits = rec.get("citations") or []
    if not answer or rec.get("error"):
        return False, ["无答案或报错"]
    if task["expect"] == "refuse":
        refused = bool(_REFUSE.search(answer)) and not cits
        labeled = rec.get("source") == "web" and bool(_LABEL.search(answer))
        return (refused or labeled), [] if (refused or labeled) else ["库外题未拒答/未标注"]
    picked = _cited_recipes(answer, cits, recipes)
    reasons: list[str] = []
    if len(picked) < int(task.get("min_dishes") or 1):
        reasons.append(f"引用菜数 {len(picked)} < {task.get('min_dishes')}")
    cats = {c for r in picked for c in (r.get("category") or [])}
    if task.get("need_soup") and "soup" not in cats:
        reasons.append("缺汤")
    if task.get("forbid_soup") and "soup" in cats:
        reasons.append("带了汤")
    for need in task.get("required_categories") or []:
        if need not in cats:
            reasons.append(f"缺类目 {need}")
    max_time = task.get("max_time")
    if max_time:
        bad = [(r.get("display_name"), r.get("time_minutes")) for r in picked
               if isinstance(r.get("time_minutes"), int) and r["time_minutes"] > max_time]
        if bad:
            reasons.append(f"超时：{bad[:2]}")
    exclusions = [e for e in (task.get("exclusions") or []) if e]
    if exclusions:
        bad = [r.get("display_name") for r in picked
               if any(e in " ".join(str(i.get("name", "")) + str(i.get("raw", ""))
                                    for i in (r.get("ingredients") or [])) for e in exclusions)]
        if bad:
            reasons.append(f"含忌口：{bad[:2]}")
    for ing in task.get("must_include_ingredients") or []:
        if not any(ing in " ".join(str(i.get("name", "")) + str(i.get("raw", ""))
                                   for i in (r.get("ingredients") or [])) for r in picked):
            reasons.append(f"没用 {ing}")
    if task.get("tools"):
        tool = task["tools"][0]
        hit = any(tool in (r.get("tools") or []) or tool in str(r.get("steps") or "")
                  for r in picked)
        if not hit:
            reasons.append(f"没用 {tool}")
    return not reasons, reasons


async def main_async(mode: str) -> dict:
    from cookrag.obs.warmup import warmup_all
    print("warmup:", await warmup_all(verbose=True), flush=True)
    tasks = _load_tasks()
    recipes = _load_recipes()
    rows = []
    for task in tasks:
        rec = await run_case(task["query"], session_id=f"task-{task['id']}",
                             user_id="eval-task", mode=mode)
        ok, reasons = _check(task, rec, recipes)
        traces = rec.get("traces") or []
        row = {
            "id": task["id"], "query": task["query"], "ok": ok, "reasons": reasons,
            "answer": (rec.get("answer") or "")[:800],
            "latency_ms": rec.get("elapsed_ms") or 0,
            "citations": [c.get("display_name") for c in (rec.get("citations") or [])],
            "steps": sum(1 for t in traces if t.get("span") == "agent_step"),
            "tool_calls": sum(1 for t in traces if t.get("span") == "agent_tool"),
            "tools": [t.get("tool") for t in traces if t.get("span") == "agent_tool"],
            "exhausted": any(t.get("span") == "agent_answer" and t.get("exhausted")
                             for t in traces),
        }
        rows.append(row)
        print(f"[{task['id']}] {'PASS' if ok else 'FAIL'} "
              f"{row['latency_ms']}ms tools={row['tool_calls']} {reasons}", flush=True)
    ok = [1.0 if r["ok"] else 0.0 for r in rows]
    return {
        "mode": mode, "n": len(rows),
        "success": bootstrap_ci(ok),
        "rows": rows,
        "avg_steps": round(sum(r["steps"] for r in rows) / len(rows), 2),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / len(rows), 2),
        "avg_latency_ms": int(sum(r["latency_ms"] for r in rows) / len(rows)),
        "exhausted": sum(1 for r in rows if r["exhausted"]),
    }


def render(out: dict) -> str:
    s = out["success"]
    lines = ["# 多步任务轨迹评测", "",
             f"- 模式：{out['mode']}；n={out['n']}；成功率 {s['mean']:.3f}"
             f"（95% CI {s['ci95'][0]:.3f}–{s['ci95'][1]:.3f}）",
             f"- 平均步数 {out['avg_steps']}；平均工具调用 {out['avg_tool_calls']}；"
             f"预算耗尽 {out['exhausted']} 条；平均延迟 {out['avg_latency_ms']} ms",
             "", "| id | 结果 | 引用 | 工具 | 失败原因 |", "|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['id']} | {'✓' if r['ok'] else '✗'} "
                     f"| {', '.join([x for x in r['citations'] if x][:4]) or '—'} "
                     f"| {', '.join([x for x in r['tools'] if x][:4]) or '—'} "
                     f"| {'；'.join(r['reasons']) or '—'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["workflow", "agent"], default="agent")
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
    out = asyncio.run(main_async(args.mode))
    path = REPO / "reports" / f"agent_tasks_{args.mode}"
    path.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    md = render(out)
    path.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
