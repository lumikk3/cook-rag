"""真实问法评测（author-written realistic queries）。

与 golden_retrieval 的区别：
- 数据来自 `data/eval/real_user_queries.jsonl`，人工撰写、覆盖口语/约束/常识；
- 检索成功按 gold 命中判定，约束样本额外统计「返回结果违反时间/忌口」的比例；
- 所有比例都给 bootstrap 95% CI，样本量一并写入报告；
- 生成维度只抽样子集跑端到端，避免把 60 条全部走一遍大模型。
"""
from __future__ import annotations

import json
from typing import Any

from ..agentic.checks import style_checks
from ..agentic.judge import judge
from ..agentic.router import complexity, plan_channels
from ..common.models import Filters
from ..intent.classifier import _extract_entities, _load_dish_names, classify_rule
from ..intent.fasttext_model import predict
from ..intent.lexicon import infer_categories
from ..tools.recipe import SearchRecipesTool, _load_recipes
from . import metrics
from .harness import run_case
from .suites import _evidence_of, _faithfulness

DATA = "real_user_queries.jsonl"


def load_rows(data_dir) -> list[dict]:
    path = data_dir / "eval" / DATA
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _meta() -> dict[str, dict]:
    out = {}
    for did, r in _load_recipes().items():
        out[did] = {
            "name": r.get("display_name") or did,
            "category": list(r.get("category") or []),
            "time": r.get("time_minutes"),
            "ingredients": " ".join(f"{i.get('name', '')} {i.get('raw', '')}"
                                    for i in (r.get("ingredients") or [])),
        }
    return out


def _candidates(ranked: list[str], meta: dict[str, dict], limit: int = 8) -> list[dict]:
    out = []
    for did in ranked[:limit]:
        m = meta.get(did)
        if not m:
            continue
        out.append({"id": did, "name": m["name"], "category": m["category"],
                    "time": m["time"], "ingredients": m["ingredients"][:200],
                    "steps": ""})
    return out


def _violates(row: dict, ranked: list[str], meta: dict[str, dict], k: int = 5) -> bool:
    """返回的 top-k 是否违反明确约束：超时或含忌口食材。"""
    max_time = row.get("max_time")
    exclusions = [e for e in (row.get("exclusions") or []) if e]
    tools = [t for t in (row.get("tools") or []) if t]
    for did in ranked[:k]:
        m = meta.get(did) or {}
        t = m.get("time")
        if max_time is not None and isinstance(t, int) and t > max_time:
            return True
        text = m.get("ingredients", "")
        if any(e in text for e in exclusions):
            return True
        if tools and tools[0] not in text and tools[0] not in (row.get("query") or ""):
            # 工具约束只做提示，不判违规（很多菜谱原文不写工具）
            continue
    return False


def _row_filters(row: dict) -> Filters:
    return Filters(max_time_minutes=row.get("max_time"),
                   exclude_ingredients=list(row.get("exclusions") or []),
                   tools=list(row.get("tools") or []))


def _plan(query: str, row: dict) -> Any:
    names = _load_dish_names()
    ent = _extract_entities(query, names)
    cats = infer_categories(query)
    label, conf, margin, _ = predict(query)
    intent = row.get("intent") or label or classify_rule(query, names).type.value
    n_con = sum(1 for v in (bool(ent.ingredients), bool(ent.exclusions),
                            ent.servings is not None, ent.time_limit is not None,
                            bool(ent.flavor)) if v)
    c_score, _ = complexity(query, conf=conf, constraints=n_con)
    return plan_channels(intent, uncertain=bool(conf < 0.55 or margin < 0.15),
                         has_dish=bool(ent.dish_name),
                         has_ingredients=bool(cats or ent.ingredients),
                         has_entities=bool(cats or ent.ingredients),
                         complexity_score=c_score, query=query)


async def run_real(data_dir, *, gen_limit: int = 20, llm_judge: bool = True,
                   do_retrieval: bool = True, do_generation: bool = True) -> dict:
    rows = load_rows(data_dir)
    meta = _meta()
    tool = SearchRecipesTool()
    hits: list[float] = []
    mrrs: list[float] = []
    violations: list[float] = []
    refusal: list[float] = []
    failures: list[dict] = []
    records: list[dict] = []

    for row in rows if do_retrieval else []:
        plan = _plan(row["query"], row)
        res = await tool.run(row["query"], filters=_row_filters(row), top_k=10,
                             include_knowledge=(row.get("intent") == "knowledge_query"),
                             channels=plan.channels)
        ranked = [d["dish_id"] for d in (res.data or [])]
        records.append({"id": row["id"], "query": row["query"], "kind": row["kind"],
                        "ranked": ranked, "channels": plan.channels})

        if row["answerable"]:
            gold = set(row.get("gold_ids") or [])
            hit = bool(gold & set(ranked[:5]))
            hits.append(1.0 if hit else 0.0)
            rr = 1.0
            for i, did in enumerate(ranked, 1):
                if did in gold:
                    rr = 1.0 / i
                    break
            mrrs.append(rr)
            if row.get("max_time") or row.get("exclusions"):
                violations.append(1.0 if _violates(row, ranked, meta) else 0.0)
            if not hit:
                failures.append({"id": row["id"], "query": row["query"], "stage": "retrieve",
                                 "detail": f"前5未命中；返回：{[meta.get(d, {}).get('name', d) for d in ranked[:3]]}"})
        else:
            verdict = await judge(row["query"], _candidates(ranked, meta),
                                  constraints={"category": list(infer_categories(row["query"]))},
                                  expected_category=list(infer_categories(row["query"])),
                                  offline=False,
                                  intent_type=str(row.get("intent") or "recipe_recommend"))
            refusal.append(0.0 if verdict.usable else 1.0)
            if verdict.usable:
                failures.append({"id": row["id"], "query": row["query"], "stage": "judge",
                                 "detail": "库外问题被放行"})

    # ---- 生成子集：按 kind 分层抽，控制成本 ----
    gen_records = []
    gen_rows = [r for r in rows if r["answerable"]]
    step = max(1, len(gen_rows) // max(1, gen_limit))
    sample = gen_rows[::step][:gen_limit] if do_generation else []
    for row in sample:
        rec = await run_case(row["query"], session_id=f"real-eval-{row['id']}",
                             user_id="eval-real")
        gen_records.append(rec)
        if rec.get("error"):
            failures.append({"id": row["id"], "query": row["query"], "stage": "generate",
                             "detail": f"编排器报错：{rec['error'].get('code')}"})

    cite = []
    fmt = []
    faiths = []
    for row, rec in zip(sample, gen_records, strict=True):
        ans = rec.get("answer") or ""
        if not ans.strip():
            fmt.append(0.0)
            continue
        checks = style_checks(ans, web=(rec.get("source") == "web"), query=row["query"])
        fmt.append(1.0 if all(c["passed"] for c in checks) else 0.0)
        cits = rec.get("citations") or []
        if cits:
            used = sum(1 for c in cits if c.get("display_name") and c["display_name"] in ans)
            cite.append(used / len(cits))
        if llm_judge and row["kind"] in ("explicit", "paraphrase", "constraint", "knowledge"):
            f = await _faithfulness(ans, _evidence_of(cits))
            if f is not None:
                faiths.append(f)

    lat = metrics.aggregate_latency(gen_records)
    return {
        "dataset": DATA,
        "source": "author_written_realistic",
        "n_total": len(rows),
        "n_answerable": sum(1 for r in rows if r["answerable"]),
        "n_no_answer": sum(1 for r in rows if not r["answerable"]),
        "retrieval": {
            "recall_at_5": metrics.bootstrap_ci(hits),
            "mrr": metrics.bootstrap_ci(mrrs),
            "constraint_violation_rate": metrics.bootstrap_ci(violations),
            "n_constraint": len(violations),
        },
        "refusal": {
            "accuracy": metrics.bootstrap_ci(refusal),
            "n": len(refusal),
        },
        "generation": {
            "n": len(gen_records),
            "citation_precision": metrics.bootstrap_ci(cite),
            "format_compliance": metrics.bootstrap_ci(fmt),
            "faithfulness": metrics.bootstrap_ci(faiths),
            "latency": lat,
        },
        "by_kind": _by_kind(rows, records),
        "failures": failures[:20],
        "records": records,
    }


def _by_kind(rows: list[dict], records: list[dict]) -> dict:
    out: dict[str, dict] = {}
    rank = {r["id"]: r["ranked"] for r in records}
    for row in rows:
        if not row["answerable"]:
            continue
        k = row["kind"]
        bucket = out.setdefault(k, {"n": 0, "hits": 0})
        bucket["n"] += 1
        if set(row.get("gold_ids") or []) & set(rank.get(row["id"], [])[:5]):
            bucket["hits"] += 1
    for v in out.values():
        v["recall_at_5"] = round(v["hits"] / v["n"], 4) if v["n"] else None
    return out


def render_markdown(payload: dict) -> str:
    def fmt(d: dict | None) -> str:
        if not d:
            return "—"
        lo, hi = d["ci95"]
        return f"{d['mean']:.4f}（95% CI {lo:.4f}–{hi:.4f}，n={d['n']}）"

    lat = payload["generation"]["latency"]
    lines = [
        "# 真实问法评测 · author-written",
        "",
        f"- 数据：`data/eval/real_user_queries.jsonl`（{payload['n_total']} 条，"
        f"可答 {payload['n_answerable']} / 库外 {payload['n_no_answer']}）",
        "- **来源说明**：人工撰写的真实问法，不是真实用户日志；gold 由作者按语料核对。",
        "- 置信区间：case 级 bootstrap 2000 次，固定 seed，报告点估计与 95% CI。",
        "",
        "## 检索",
        "",
        "| 指标 | 结果 |",
        "|---|---|",
        f"| Recall@5 | {fmt(payload['retrieval']['recall_at_5'])} |",
        f"| MRR | {fmt(payload['retrieval']['mrr'])} |",
        f"| 约束违规率 | {fmt(payload['retrieval']['constraint_violation_rate'])} |",
        "",
        "## 拒答",
        "",
        f"- 库外拒答准确率：{fmt(payload['refusal']['accuracy'])}",
        "",
        "## 生成（抽样子集）",
        "",
        f"- n = {payload['generation']['n']}；"
        f"引用精确率 {fmt(payload['generation']['citation_precision'])}；"
        f"格式合规 {fmt(payload['generation']['format_compliance'])}；"
        f"忠实性 {fmt(payload['generation']['faithfulness'])}",
        f"- 延迟 p50/p95 = {lat.get('p50_ms', '—')}/{lat.get('p95_ms', '—')} ms",
        "",
        "## 分类型 Recall@5",
        "",
        "| kind | n | Recall@5 |",
        "|---|---|---|",
    ]
    for k, v in sorted(payload["by_kind"].items()):
        lines.append(f"| {k} | {v['n']} | {v['recall_at_5']} |")
    if payload["failures"]:
        lines += ["", "## 失败样本", ""]
        for f in payload["failures"]:
            lines.append(f"- `{f['stage']}` {f['query']} — {f['detail']}")
    return "\n".join(lines) + "\n"
