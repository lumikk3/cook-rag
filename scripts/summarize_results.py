"""汇总所有评测产物，生成一页可引用的结果表（reports/summary.md）。

只读现有报告，不重跑、不补数；缺什么就写「未跑」，避免把缺失当 0。
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports"


def _load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _latest_run(suite: str) -> dict | None:
    runs = sorted((R / "eval" / "runs").glob(f"R*_{suite}"))
    if not runs:
        return None
    return _load(runs[-1] / "eval.json")


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _ci(d: dict | None) -> str:
    if not d:
        return "—"
    lo, hi = d["ci95"]
    return f"{d['mean']:.3f}（95% CI {lo:.3f}–{hi:.3f}，n={d['n']}）"


def main() -> None:
    lines = ["# 结果汇总（只读现有报告）", ""]
    std = _latest_run("standard")
    full = _latest_run("full")
    for name, rep in (("standard", std), ("full", full)):
        if not rep:
            lines.append(f"- {name}：未跑")
            continue
        m = rep.get("metrics") or {}
        g = (m.get("graph") or {}).get("ablation") or {}
        v = ((m.get("vision") or {}).get("e2e") or {})
        lines += [f"## {name}（{rep.get('generated_at')}）", "",
                  f"- 综合分：{_fmt((rep.get('composite') or {}).get('score'), 2)}；"
                  f"环境可信：{(rep.get('env') or {}).get('reliable')}",
                  f"- 意图：{_fmt((m.get('intent') or {}).get('accuracy'))} "
                  f"(n={(m.get('intent') or {}).get('n')})；"
                  f"路由：{_fmt((m.get('route') or {}).get('accuracy'))} "
                  f"(n={(m.get('route') or {}).get('n')})",
                  f"- 检索 Recall@5：{_fmt((m.get('retrieval') or {}).get('recall_at_5'))} "
                  f"(n={(m.get('retrieval') or {}).get('n')})；"
                  f"MRR：{_fmt((m.get('retrieval') or {}).get('mrr'))}",
                  f"- 生成：faithfulness {_fmt((m.get('generation') or {}).get('faithfulness'))} "
                  f"(n={(m.get('generation') or {}).get('faithfulness_n')}；"
                  f"未判 {(m.get('generation') or {}).get('faithfulness_unjudged')})；"
                  f"引用精确率 {_fmt((m.get('generation') or {}).get('citation_precision'))}",
                  f"- 图消融增量：{_fmt(g.get('delta'))}；"
                  f"视觉 e2e top1：{_fmt(v.get('top1_accuracy'))}",
                  ""]
    real = _load(R / "real_eval.json")
    if real:
        lines += ["## 人工问法集", "",
                  f"- Recall@5：{_ci(real['retrieval']['recall_at_5'])}",
                  f"- MRR：{_ci(real['retrieval']['mrr'])}",
                  f"- 约束违规率：{_ci(real['retrieval']['constraint_violation_rate'])}",
                  f"- 拒答：{_ci(real['refusal']['accuracy'])}",
                  f"- 生成 n={real['generation']['n']}；引用 {_ci(real['generation']['citation_precision'])}；"
                  f"格式 {_ci(real['generation']['format_compliance'])}",
                  ""]
    ab = _load(R / "ab_agent.json")
    if ab:
        lines += ["## A/B（workflow vs agent）", "",
                  "| 模式 | 成功率 | p50/p95 | 平均工具调用 | 平均 LLM 调用 |",
                  "|---|---|---|---|---|"]
        for mode in ("workflow", "agent"):
            m = ab["modes"][mode]
            lines.append(f"| {mode} | {_ci(m['success'])} | {m['latency_p50']}/{m['latency_p95']} ms "
                         f"| {m['avg_tool_calls']} | {m['avg_llm_calls']} |")
        p = ab.get("paired") or {}
        lines += ["", f"- 配对：agent 赢 {p.get('agent_wins')} / 平 {p.get('ties')} / "
                      f"workflow 赢 {p.get('agent_losses')}", ""]
    tasks = _load(R / "agent_tasks_agent.json")
    if tasks:
        wf = _load(R / "agent_tasks_workflow.json")
        lines += ["## 多步任务（同 10 条）", "",
                  f"- agent：成功率 {_ci(tasks['success'])}；平均步数 {tasks['avg_steps']}；"
                  f"平均工具调用 {tasks['avg_tool_calls']}；预算耗尽 {tasks['exhausted']} 条"]
        if wf:
            lines.append(f"- workflow：成功率 {_ci(wf['success'])}；平均延迟 "
                         f"{wf['avg_latency_ms']} ms")
        lines.append("")
    lat = _load(R / "latency_default.json")
    if lat:
        lines += ["## 延迟（预热后）", "",
                  f"- p50/p90/p95 = {lat['p50_ms']}/{lat['p90_ms']}/{lat['p95_ms']} ms，n={lat['n']}",
                  ""]
    lines += ["## 口径提醒", "",
              "- `n<30` 的指标只用于回归对比，不作为效果承诺。",
              "- 人工问法集是作者撰写，不是线上用户日志。",
              "- 延迟主要受上游 LLM 供应商限制；模型加载已移到启动预热。"]
    out = "\n".join(lines) + "\n"
    (R / "summary.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
