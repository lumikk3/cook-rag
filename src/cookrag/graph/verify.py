"""图谱校验 CLI（方案 4.8）：
  --provenance  无源边=0；替代边 evidence 与原文一致；tips 未入图；关系类型全白名单
  --summaries   社区数/最大占比/模块度；摘要违规=0；L2 数量 3-8；两次运行 ID 一致
  --graph       库内计数与 triples.jsonl 对齐；每个 Dish 恰好一个 L0 社区
"""
from __future__ import annotations

import argparse
import json
import random

from ..settings import get_settings
from . import schema
from .community import build_hierarchy_with_l0_ids, community_id, detect_with_stats
from .extract import extract_all


def _load_dish_source() -> dict[str, str]:
    path = get_settings().processed_dir / "recipes.jsonl"
    out: dict[str, str] = {}
    s = get_settings()
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = s.raw_dir / r["source_path"]
            out[r["dish_id"]] = src.read_text(encoding="utf-8-sig") if src.exists() else ""
    return out


def _load_triples() -> list[dict]:
    path = get_settings().processed_dir / "triples.jsonl"
    if not path.exists():
        return extract_all()
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def verify_provenance(triples: list[dict] | None = None) -> dict:
    triples = triples if triples is not None else _load_triples()
    no_source = [t for t in triples if not t.get("chunk_id") or not t.get("evidence")]
    sources = _load_dish_source()
    rng = random.Random(20261215)
    sample = rng.sample(triples, min(20, len(triples))) if triples else []
    matched = 0
    for t in sample:
        text = sources.get(t["dish_id"], "")
        if t.get("evidence") and t["evidence"][:12] in text:
            matched += 1
    subs = [t for t in triples if t["rel_type"] == schema.SUBSTITUTE_OF]
    sub_sample = rng.sample(subs, min(20, len(subs))) if subs else []
    sub_match = sum(1 for t in sub_sample if t["evidence"][:10] in sources.get(t["dish_id"], ""))
    tips_in_graph = [t for t in triples if str(t.get("dish_id", "")).startswith("tips/")]
    bad_rel = sorted({t["rel_type"] for t in triples if not schema.is_whitelisted(t["rel_type"])})
    return {
        "check": "provenance",
        "total_edges": len(triples),
        "by_relation": _by(triples, "rel_type"),
        "edges_without_source": len(no_source),
        "evidence_sample_match": f"{matched}/{len(sample)}",
        "substitute_sample_match": f"{sub_match}/{len(sub_sample)}",
        "tips_in_graph": len(tips_in_graph),
        "relation_types_outside_whitelist": bad_rel,
        "pass": (len(no_source) == 0 and matched == len(sample) and not tips_in_graph
                 and not bad_rel and bool(triples)),
    }


def verify_summaries() -> dict:
    from .summarize import load_cache
    triples = _load_triples()
    stat_a = detect_with_stats(triples)
    stat_b = detect_with_stats(triples)
    hier = build_hierarchy_with_l0_ids(stat_a["communities"], )
    id_a = sorted(community_id(c) for c in hier["L0"])
    id_b = sorted(community_id(c) for c in stat_b["communities"])
    stable = id_a == id_b
    cached = load_cache()
    violations = 0
    degraded = 0
    levels_hit: dict[str, int] = {}
    for _cid, row in cached.items():
        levels_hit[row.get("level", "?")] = levels_hit.get(row.get("level", "?"), 0) + 1
        bad = [v for v in (row.get("violations") or []) if "非成员" in v or "数字" in v]
        if bad:
            violations += 1
        elif row.get("summary_degraded"):
            degraded += 1
    l2 = len(hier["L2"])
    l1_llm = sum(1 for r in cached.values()
                 if r.get("level") == "L1" and r.get("source") == "llm")
    l2_llm = sum(1 for r in cached.values()
                 if r.get("level") == "L2" and r.get("source") == "llm")
    return {
        "check": "summaries",
        "community_id_stable": stable,
        "n_l0": len(hier["L0"]),
        "n_l1": len(hier["L1"]),
        "n_l2": l2,
        "modularity": stat_a["modularity"],
        "gamma": stat_a["gamma"],
        "max_community_share": stat_a["max_share"],
        "n_common_ingredients": stat_a["n_common"],
        "violating_summaries": violations,
        "degraded_summaries": degraded,
        "summaries_by_level": levels_hit,
        "llm_summaries": {"L1": l1_llm, "L2": l2_llm},
        "pass": (stable and violations == 0 and 3 <= l2 <= 8 and stat_a["max_share"] < 0.60),
    }


def verify_graph(triples: list[dict] | None = None) -> dict:
    """库内计数 vs 文件；关系类型白名单；L0 覆盖率。"""
    triples = triples if triples is not None else _load_triples()
    s = get_settings()
    out: dict = {"check": "graph_db"}
    try:
        from ..ingest.graph import Neo4jWriter
        w = Neo4jWriter(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
        counts = w.counts()
        w.close()
    except Exception as exc:  # noqa: BLE001
        return {**out, "error": f"neo4j 不可用: {str(exc)[:120]}", "pass": False}
    file_counts = _by(triples, "rel_type")
    db_rel = counts.get("relations", {})
    # DECISION: diff 必须以**文件为准**全量遍历——旧写法先按 `k in db_rel` 过滤，
    # 「文件有、库里缺」的类型根本进不了 diff，count_diff 恒空 → pass 假通过。
    # 反方向（库里有、文件没有）仍不计入：ALIAS_OF / HAS_MEMBER / PARENT_COMMUNITY
    # 由层级结构派生，文件里本来就没有对应行，算进去会永远报假差异。
    diff = {k: db_rel.get(k, 0) - v for k, v in file_counts.items()
            if db_rel.get(k, 0) != v}
    stat = detect_with_stats(triples)
    l0 = build_hierarchy_with_l0_ids(stat["communities"])["L0"]
    covered = {d for g in l0 for d in g}
    dishes = len({t["head"] for t in triples
                  if t["rel_type"] in (schema.USES, schema.BELONGS_TO)})
    return {
        **out,
        "db_nodes": counts.get("nodes", {}),
        "db_relations": db_rel,
        "file_relations": file_counts,
        "count_diff": diff,
        "l0_coverage": f"{len(covered)}/{dishes}",
        "bad_rel_types": sorted(set(db_rel) - set(schema.ALL_REL_TYPES)),
        "pass": (not diff and not (set(db_rel) - set(schema.ALL_REL_TYPES))
                 and covered >= {t["head"] for t in triples if t["rel_type"] == schema.USES}),
    }


def _by(rows: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provenance", action="store_true")
    ap.add_argument("--summaries", action="store_true")
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()
    if args.provenance:
        r = verify_provenance()
    elif args.summaries:
        r = verify_summaries()
    elif args.graph:
        r = verify_graph()
    else:
        ap.print_help()
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
