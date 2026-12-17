"""图通道评估（方案 8.2）：实体链接 / 约束求解精确率 / 替代证据 / 全局覆盖 / 延迟 / 消融。

数据来自 `data/eval/golden_graph.jsonl`（由 scripts/build_eval_graph.py 从图数据反推生成）。
"""
from __future__ import annotations

import asyncio
import time

from ..common.logging import get_logger
from ..graph.normalize import norm
from ..settings import get_settings

log = get_logger("eval.graph")

DATA_NAME = "golden_graph.jsonl"


def _load() -> list[dict]:
    from .suites import load_rows

    return load_rows(DATA_NAME)


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 1)


_USES: dict[str, set[str]] = {}
_LOADED = False


def _load_uses() -> dict[str, set[str]]:
    """从 triples.jsonl 直接建 USES 索引：判约束是否被违反不该依赖后端实现
    （Neo4j 后端没有内存 uses 字典，会把所有菜都判成「缺必需食材」）。"""
    global _LOADED
    if _LOADED:
        return _USES
    import json

    from ..graph import schema
    from ..settings import REPO_ROOT

    path = REPO_ROOT / "data/processed/triples.jsonl"
    uses: dict[str, set[str]] = {}
    if path.is_file():
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("rel_type") == schema.USES:
                uses.setdefault(t["head"], set()).add(t["tail"])
    _USES.update(uses)
    _LOADED = True
    return _USES


def _uses_of(store, dish_id: str) -> list[str]:
    return list(_load_uses().get(dish_id, set()))


def _category_of(store, dish_id: str) -> str:
    """dish_id 的前缀就是类别（meat_dish/红烧肉），比查后端稳。"""
    if "/" in dish_id:
        return dish_id.split("/")[0]
    cats = getattr(store, "by_label", {}).get("BELONGS_TO", {}) or {}
    for cat, dishes in cats.items():
        if dish_id in dishes:
            return cat
    return ""


async def run_graph(limit: int | None = None, use_llm_link: bool = False,
                    ablation: bool = True) -> dict:
    from ..common.models import Filters
    from ..retrieval.graph_global import global_retrieve
    from ..retrieval.graph_link import link_timed
    from ..retrieval.graph_local import local_retrieve, substitute_evidence
    from ..retrieval.graph_store import get_graph_store

    cases = _load()
    if limit:
        cases = cases[:limit]
    s = get_settings()
    store = get_graph_store(s)
    gc = s.retrieval_cfg.get("graph", {})

    link_hit = link_n = 0
    cons_ok = cons_n = cons_viol = 0
    sub_ok = sub_n = 0
    cov_ok = cov_n = 0
    ev_total = ev_chunk = 0
    local_ms: list[float] = []
    global_ms: list[float] = []
    failures: list[dict] = []

    # 预热：社区摘要向量首次要现算/加载，算进延迟会把全局 p95 拖成假数字
    try:
        await asyncio.to_thread(global_retrieve, "有哪些适合带饭的菜", store, s, 3)
    except Exception:  # noqa: BLE001
        pass

    for c in cases:
        exp = c.get("expect") or {}
        kind = c.get("kind")
        want = {norm(x) for x in (exp.get("linked") or [])}

        try:
            linked, _ms = await link_timed(c["query"], s, store,
                                           use_llm=use_llm_link)
        except Exception as exc:  # noqa: BLE001
            # DECISION: 链接失败时用空 LinkedEntities 而不是 None——后续 local_retrieve
            # 需要非空对象，None 会在检索阶段炸成第二处错误（掩盖原始异常）
            from ..retrieval.graph_link import LinkedEntities

            linked = LinkedEntities()
            failures.append({"query": c["query"], "stage": "graph_link",
                             "detail": f"链接异常 {str(exc)[:60]}"})
        if linked is not None and want:
            link_n += 1
            got = {norm(x) for x in (linked.ingredients + linked.tools + linked.techniques)}
            if want <= got:
                link_hit += 1
            else:
                failures.append({"query": c["query"], "stage": "graph_link",
                                 "detail": f"期望 {sorted(want)} 实得 {sorted(got)[:6]}"})

        if kind in ("local", "constraint"):
            f = Filters(include_ingredients=list(exp.get("include") or []),
                        exclude_ingredients=list(exp.get("exclude") or []))
            t0 = time.perf_counter()
            lr = await asyncio.to_thread(local_retrieve, store, f, linked, gc, 50)
            local_ms.append((time.perf_counter() - t0) * 1000)
            inc = {norm(x) for x in (exp.get("include") or [])}
            excl = {norm(x) for x in (exp.get("exclude") or [])}
            bad = []
            for did in list(lr.dish_scores)[:8]:
                ings = {norm(x) for x in _uses_of(store, did)}
                if inc and not (inc & ings):
                    bad.append((did, "缺必需食材"))
                if excl and (excl & ings):
                    bad.append((did, "含排除食材"))
            cons_n += 1
            if bad:
                cons_viol += len(bad)
                failures.append({"query": c["query"], "stage": "graph_local",
                                 "detail": f"约束被违反：{bad[:2]}"})
            else:
                cons_ok += 1
            for e in lr.evidence:
                ev_total += 1
                if e.get("chunk_id"):
                    ev_chunk += 1

        if kind == "substitute":
            sub_n += 1
            rows = substitute_evidence(store, exp.get("linked") or [], limit=8)
            ok = bool(rows) and all(r.get("chunk_id") and (r.get("evidence") or "").strip()
                                    for r in rows)
            if ok:
                sub_ok += 1
            else:
                failures.append({"query": c["query"], "stage": "graph_substitute",
                                 "detail": f"替代证据缺失或无出处（{len(rows)} 条）"})

        if kind == "global":
            t0 = time.perf_counter()
            gr = await asyncio.to_thread(global_retrieve, c["query"], store, s, 8)
            global_ms.append((time.perf_counter() - t0) * 1000)
            cats = set(exp.get("categories") or [])
            top = [d for d, _ in gr.dishes[:5]]
            hit = sum(1 for d in top if _category_of(store, d) in cats)
            cov_n += 1
            if top and hit / len(top) >= 0.8:
                cov_ok += 1
            else:
                failures.append({"query": c["query"], "stage": "graph_global",
                                 "detail": f"品类覆盖 {hit}/{len(top)}"})

    out = {
        "n": len(cases),
        "link_accuracy": round(link_hit / link_n, 4) if link_n else None,
        "link_cases": link_n,
        "constraint_precision": round(cons_ok / cons_n, 4) if cons_n else None,
        "constraint_violations": cons_viol,
        "substitute_evidence_rate": round(sub_ok / sub_n, 4) if sub_n else None,
        "global_coverage": round(cov_ok / cov_n, 4) if cov_n else None,
        "evidence_chunk_id_rate": round(ev_chunk / ev_total, 4) if ev_total else None,
        "local_p95_ms": _p95(local_ms),
        "global_p95_ms": _p95(global_ms),
        "backend": getattr(store, "backend", "memory"),
        "failures": failures[:12],
    }
    if ablation:
        out["ablation"] = await _ablation(cases, top_n=40)
    return out


def _ablation_conclusion(r5_delta: float, top1_delta: float, viol_delta: float,
                         constraint_n: int) -> str:
    if r5_delta >= 0.02 or top1_delta >= 0.02:
        return f"图有正收益：recall@5 {r5_delta:+.2f}、top1 {top1_delta:+.2f}"
    if viol_delta >= 0.05:
        return f"图主要作用是压约束违规：违规率下降 {viol_delta:.0%}"
    if constraint_n == 0:
        return "本轮没有约束样本，测不出图的差异（需补 constraint 样本）"
    return ("无正向增量：约束由检索层硬过滤保证，图在召回/排序上没有正收益"
            f"（recall@5 {r5_delta:+.2f}、top1 {top1_delta:+.2f}、"
            f"违规率 {viol_delta:+.0%}）；图的价值只剩证据可溯源与概览检索，权重不宜高")


async def _ablation(cases: list[dict], top_n: int = 40) -> dict:
    """图开关消融：同批问句 graph off vs local。

    DECISION: 只看 recall@5 会误判——这批样本里语义检索本来就召得回，
    开图/关图都是 0.975，delta=0 会让「图没用」的结论建立在评估缺陷上。
    图真正解决的是「含 A 不含 B」这类硬约束，所以同时报约束违规率与 top1 命中：
    图在的时候 top5 里出现被排除食材的比例应当明显下降。
    """
    from ..common.models import Filters
    from ..retrieval.pipeline import get_pipeline

    locals_ = [c for c in cases if c.get("kind") == "local"]
    constraints = [c for c in cases if c.get("kind") == "constraint"]
    # 分层各取一半：按文件顺序截断会全取到 local，约束违规率永远是 0，指标形同虚设
    half = max(1, top_n // 2)
    pick = constraints[:half] + locals_[:top_n - min(len(constraints), half)]
    pick = pick[:top_n]
    if not pick:
        return {"note": "无 local/constraint 样本，跳过消融"}
    uses = _load_uses()
    pipe = get_pipeline()
    rows = {k: {"hit5": 0, "hit1": 0, "viol": 0, "cn": 0, "n": 0, "ms": 0.0}
            for k in ("off", "on")}
    for c in pick:
        exp = c.get("expect") or {}
        gold = set(c.get("gold_ids") or [])
        exclude = [x for x in (exp.get("exclude") or []) if x]
        f = Filters(include_ingredients=list(exp.get("include") or []),
                    exclude_ingredients=exclude)
        for key, mode in (("off", "off"), ("on", "local")):
            t0 = time.perf_counter()
            r = await pipe.retrieve(c["query"], f, graph_mode=mode,
                                    extra_terms=list(exp.get("include") or []))
            rows[key]["ms"] += (time.perf_counter() - t0) * 1000
            rows[key]["n"] += 1
            top5 = [h.dish_id for h in r.hits[:5]]
            if gold and (set(top5) & gold):
                rows[key]["hit5"] += 1
            if gold and top5 and top5[0] in gold:
                rows[key]["hit1"] += 1
            if exclude:
                rows[key]["cn"] += 1
                if any(set(uses.get(d, set())) & set(exclude) for d in top5):
                    rows[key]["viol"] += 1

    def rate(key: str, field: str, denom_key: str = "n") -> float:
        d = max(rows[key][denom_key], 1)
        return round(rows[key][field] / d, 4)

    off_r5, on_r5 = rate("off", "hit5"), rate("on", "hit5")
    off_v, on_v = rate("off", "viol", "cn"), rate("on", "viol", "cn")
    return {
        "n": len(pick),
        "recall_at_5_off": off_r5,
        "recall_at_5_on": on_r5,
        "delta": round(on_r5 - off_r5, 4),
        "top1_off": rate("off", "hit1"),
        "top1_on": rate("on", "hit1"),
        "top1_delta": round(rate("on", "hit1") - rate("off", "hit1"), 4),
        "violation_off": off_v,
        "violation_on": on_v,
        "violation_delta": round(on_v - off_v, 4),
        "constraint_cases": rows["off"]["cn"],
        "avg_ms_off": round(rows["off"]["ms"] / max(rows["off"]["n"], 1), 1),
        "avg_ms_on": round(rows["on"]["ms"] / max(rows["on"]["n"], 1), 1),
        # 判定「图值不值」：召回或排序有提升，或者约束违规明显下降
        "meets_target": bool((on_r5 - off_r5) >= 0.02
                             or (rate("on", "hit1") - rate("off", "hit1")) >= 0.02
                             or (off_v - on_v) >= 0.05),
        # 三项都没差异时给一句人话，免得读报告的人以为「指标坏了」
        "conclusion": _ablation_conclusion(on_r5 - off_r5,
                                          rate("on", "hit1") - rate("off", "hit1"),
                                          off_v - on_v, int(rows["off"]["cn"])),
    }
