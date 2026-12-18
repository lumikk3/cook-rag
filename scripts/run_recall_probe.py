"""类别级召回探针（确定性，不调用 LLM）。

测的是「按食材/约束推荐」这一类问题的三个环节：
1. 约束抽取：问句里的食材/忌口/时间/厨具是否进了 Filters；
2. 全量召回：硬条件命中的菜是否全部进入结构化候选池；
3. 预排准确率：top5 是否都以该食材为主料、是否违反硬约束。

用法：
    python scripts/run_recall_probe.py
    python scripts/run_recall_probe.py --limit 10
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from cookrag.common.models import Filters
from cookrag.intent.classifier import classify_rule
from cookrag.intent.lexicon import infer_categories
from cookrag.retrieval.ingredient_family import (
    dish_satisfies,
    has_ingredient,
    normalize,
)
from cookrag.retrieval.pipeline import RetrievalPipeline
from cookrag.settings import get_settings
from cookrag.tools.recipe import _load_recipes
from cookrag.tools.registry import make_filters

# 回归门禁用：低于任一阈值即失败。数值取当前真实语料基线再留少量余量，
# 调低阈值必须和基线一起改，否则门禁会悄悄失效。
GATES = {
    "extract_accuracy": 0.98,
    "mean_recall": 0.98,
    "mean_precision": 0.95,
    "mean_top5_main_rate": 0.95,
    "mean_coverage": 0.90,
}
MAX_VIOLATIONS = 0


def _same_family(a: str, b: str) -> bool:
    # 用 has_ingredient 的包含匹配：鸡腿肉/鸡翅中/鲜仔鸭肉都能对回族名
    return (has_ingredient([a], b) or has_ingredient([b], a)
            or normalize(a) == normalize(b))


def _ground_filters(case: dict) -> Filters:
    return Filters(
        include_ingredients=[case["ingredient"]],
        exclude_ingredients=list(case.get("exclude") or []),
        max_time_minutes=case.get("max_time"),
        tools=list(case.get("tools") or []),
    )


def _eligible(case: dict, recipes: dict) -> set[str]:
    gf = _ground_filters(case)
    out: set[str] = set()
    for did, rec in recipes.items():
        if "tips" in (rec.get("category") or []):
            continue
        if dish_satisfies(rec, gf):
            out.add(did)
    return out


def _relaxed_eligible(case: dict, recipes: dict) -> set[str]:
    """放宽时间/厨具后还剩多少道菜；用来区分「真没有」和「需要放宽」。"""
    gf = Filters(
        include_ingredients=[case["ingredient"]],
        exclude_ingredients=list(case.get("exclude") or []),
    )
    out: set[str] = set()
    for did, rec in recipes.items():
        if "tips" in (rec.get("category") or []):
            continue
        if dish_satisfies(rec, gf):
            out.add(did)
    return out


def _ranked_top5(pipe: RetrievalPipeline, hits: list, filters: Filters) -> list:
    return pipe._cheap_rank(hits, filters, [])[:5]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/eval/recall_probe_v1.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="reports/recall_probe")
    ap.add_argument("--check", action="store_true",
                    help="低于回归阈值时返回非零退出码（Makefile/CI 门禁用）")
    args = ap.parse_args()

    path = Path(args.path)
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if args.limit:
        cases = cases[: args.limit]
    recipes = _load_recipes()

    # 轻量管道：只要元数据、过滤与预排，不连 Milvus/ES，也不加载模型
    pipe = object.__new__(RetrievalPipeline)
    pipe.s = get_settings()
    pipe.cfg = pipe.s.retrieval_cfg
    pipe._meta_cache = None

    results: list[dict] = []
    t0 = time.perf_counter()
    for case in cases:
        term = case["ingredient"]
        expected = [term, *(case.get("also_ingredients") or [])]
        intent = classify_rule(case["query"])
        filters = make_filters(intent.entities, infer_categories(case["query"]))
        extracted = list(filters.include_ingredients or [])
        extract_ok = all(any(_same_family(t, e) for t in extracted) for e in expected)

        eligible = _eligible(case, recipes)
        relaxed = _relaxed_eligible(case, recipes)
        hits = pipe._metadata_recall(filters, include_knowledge=False, vegetarian=False)
        recalled = {h.dish_id for h in hits}
        hit = eligible & recalled
        recall = len(hit) / len(eligible) if eligible else None
        precision = len(hit) / len(recalled) if recalled else (1.0 if not eligible else 0.0)

        top5 = _ranked_top5(pipe, hits, filters)
        # 违规只算硬约束（忌口/时间/厨具）；食材覆盖单列，避免把「牛肉+土豆只用了土豆」
        # 误记成违规。
        hf = Filters(exclude_ingredients=list(case.get("exclude") or []),
                     max_time_minutes=case.get("max_time"),
                     tools=list(case.get("tools") or []))
        names = {
            h.dish_id: [str(i.get("name") or "") for i in
                        (recipes.get(h.dish_id, {}).get("ingredients") or [])]
            for h in top5
        }
        # 多食材问句里，土豆主料、牛肉配角的菜同样切题；主料命中按「任一
        # 目标食材出现在前 2 位」算，而不是只认第一个食材。
        main = sum(1 for did in names if any(
            any(_same_family(e, n) for n in names[did][:2]) for e in expected))
        coverage = (
            sum(sum(1 for e in expected
                    if any(_same_family(e, n) for n in names[did])) / len(expected)
                for did in names) / max(len(names), 1)
        )
        violations = sum(
            1 for h in top5 if not dish_satisfies(recipes.get(h.dish_id, {}), hf)
        )
        results.append({
            "id": case["id"], "query": case["query"], "ingredient": term,
            "phrasing": case.get("phrasing"),
            "extracted": extracted, "extract_ok": extract_ok,
            "eligible": len(eligible), "relaxed_eligible": len(relaxed),
            "recalled": len(recalled),
            "recall": None if recall is None else round(recall, 4),
            "precision": round(precision, 4),
            "top5": [h.dish_id for h in top5],
            "top5_main": main,
            "top5_main_rate": round(main / len(top5), 4) if top5 else None,
            "coverage": round(coverage, 4) if top5 else None,
            "violations": violations,
        })

    elapsed = time.perf_counter() - t0
    n = len(results)
    by_term: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_term[r["ingredient"]].append(r)

    scored = [r for r in results if r["recall"] is not None]
    quality = [r for r in scored if r["top5_main_rate"] is not None]
    needs_relax = [r for r in results if r["eligible"] == 0 and r["relaxed_eligible"] > 0]
    unsatisfiable = [r for r in results
                     if r["eligible"] == 0 and r["relaxed_eligible"] == 0]

    def _mean(items: list[dict], key: str) -> float:
        return round(sum(r[key] for r in items) / len(items), 4) if items else 0.0

    overall = {
        "cases": n,
        "eligible_cases": len(scored),
        "no_eligible_cases": n - len(scored),
        "needs_relax_cases": [r["id"] for r in needs_relax],
        "unsatisfiable_cases": [r["id"] for r in unsatisfiable],
        "extract_accuracy": round(sum(r["extract_ok"] for r in results) / n, 4),
        "mean_recall": _mean(scored, "recall"),
        "mean_precision": _mean(results, "precision"),
        "mean_top5_main_rate": _mean(quality, "top5_main_rate"),
        "mean_coverage": _mean(quality, "coverage"),
        "violations": sum(r["violations"] for r in results),
        "elapsed_s": round(elapsed, 3),
        "by_term": {
            term: {
                "cases": len(rs),
                "extract_accuracy": round(sum(r["extract_ok"] for r in rs) / len(rs), 4),
                "mean_recall": _mean([r for r in rs if r["recall"] is not None], "recall"),
                "mean_top5_main_rate": _mean(
                    [r for r in rs if r["top5_main_rate"] is not None], "top5_main_rate"),
                "violations": sum(r["violations"] for r in rs),
            }
            for term, rs in sorted(by_term.items())
        },
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"overall": overall, "cases": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = [
        "# 类别级召回探针",
        "",
        f"- 用例：{n}；耗时：{elapsed:.2f}s（确定性，不调 LLM）",
        f"- 约束抽取准确率：{overall['extract_accuracy']:.4f}",
        f"- 全量召回均值：{overall['mean_recall']:.4f}（{overall['eligible_cases']} 条有可召回菜）",
        f"- 需放宽约束：{len(needs_relax)} 条（时间/厨具在语料里无解；"
        f"生产链路无解兜底会保留主食材/忌口，仅放宽时间/厨具/难度/类目并在答案标注）；"
        f"完全无解：{len(unsatisfiable)} 条",
        f"- 精确率均值：{overall['mean_precision']:.4f}；多食材覆盖均值：{overall['mean_coverage']:.4f}"
        f"（top5 指标只统计有可召回菜的用例）",
        f"- top5 主料命中均值：{overall['mean_top5_main_rate']:.4f}",
        f"- 硬约束违规：{overall['violations']}",
        "",
        "| 食材 | 用例 | 抽取准确率 | 全量召回 | top5 主料 | 违规 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for term, s in overall["by_term"].items():
        lines.append(f"| {term} | {s['cases']} | {s['extract_accuracy']:.4f} | "
                     f"{s['mean_recall']:.4f} | {s['mean_top5_main_rate']:.4f} | {s['violations']} |")
    bad = [r for r in results if not r["extract_ok"]
           or (r["recall"] is not None and r["recall"] < 0.95) or r["violations"]]
    if bad:
        lines += ["", "## 需要修复的用例", "",
                  "| id | query | 抽取 | 召回 | 违规 |", "|---|---|---:|---:|---:|"]
        for r in bad[:20]:
            rec = "N/A" if r["recall"] is None else f"{r['recall']:.2f}"
            lines.append(f"| {r['id']} | {r['query']} | {r['extract_ok']} | "
                         f"{rec} | {r['violations']} |")
    if needs_relax:
        lines += ["", "## 需要放宽约束的用例", "",
                  "| id | query | 放宽后可召回 |", "|---|---|---:|"]
        for r in needs_relax:
            lines.append(f"| {r['id']} | {r['query']} | {r['relaxed_eligible']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if args.check:
        failures = [f"{key}={overall[key]:.4f} < {floor}"
                    for key, floor in GATES.items() if overall[key] < floor]
        if overall["violations"] > MAX_VIOLATIONS:
            failures.append(f"violations={overall['violations']} > {MAX_VIOLATIONS}")
        if failures:
            print("\n[recall-probe] 门禁失败：" + "；".join(failures))
            raise SystemExit(1)
        print("\n[recall-probe] 门禁通过")


if __name__ == "__main__":
    main()
