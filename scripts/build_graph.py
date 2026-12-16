"""建图入口（方案 4.7）：抽取 → 归一 → 写库 → 社区 → 摘要 → 向量 → 校验。

用法：
  python scripts/build_graph.py --rebuild            # 清库全量重建
  python scripts/build_graph.py --only extract       # 只出 triples.jsonl
  python scripts/build_graph.py --only community     # 社区 + 摘要（不写库）
  python scripts/build_graph.py --skip-llm           # 摘要走模板
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.graph import schema  # noqa: E402
from cookrag.graph.community import build_hierarchy_with_l0_ids, detect_with_stats  # noqa: E402
from cookrag.graph.extract import extract_all, extract_dishes, write_triples  # noqa: E402
from cookrag.graph.normalize import load_merge_log  # noqa: E402
from cookrag.graph.summarize import summarize_all  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


def _ts() -> str:
    return time.strftime("%Y-%m-%d_%H%M")


def _load_triples() -> list[dict]:
    path = get_settings().processed_dir / "triples.jsonl"
    if not path.exists():
        return extract_all()
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def build_vectors(hierarchy: dict[str, list[list[str]]],
                  summaries: dict[str, list[dict]]) -> dict:
    """社区摘要向量（全局检索用）。缺模型时跳过并返回 available=False。"""
    s = get_settings()
    rows: list[dict] = []
    for level in ("L2", "L1"):
        for item in summaries.get(level) or []:
            if item.get("summary"):
                rows.append({"community_id": item["community_id"], "level": level,
                             "text": item["summary"], "n_members": item.get("n_members", 0)})
    if not rows:
        return {"available": False, "reason": "no summaries"}
    try:
        from cookrag.llm.embed import get_embedder
        emb = get_embedder(s)
        vecs = emb.embed([r["text"] for r in rows])
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc)[:120]}
    import numpy as np
    out = s.data_dir / "index" / "community_vectors.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vecs=np.asarray(vecs, dtype="float32"),
                        meta=np.array(json.dumps(rows, ensure_ascii=False)))
    return {"available": True, "path": str(out), "n": len(rows)}


async def run(args: argparse.Namespace) -> dict:
    s = get_settings()
    report: dict = {"ts": _ts(), "schema": schema.SCHEMA_VERSION, "args": vars(args)}
    t0 = time.perf_counter()

    if args.only in (None, "extract"):
        triples = extract_all()
        p = write_triples(triples)
        dishes = extract_dishes()
        report["extract"] = {
            "triples": len(triples), "dishes": len(dishes), "path": str(p),
            "by_relation": _by(triples),
        }
    else:
        triples = _load_triples()

    if args.only is None or args.only == "graph":
        # DECISION: 默认路径（无 --rebuild / --only graph）也必须执行 MERGE 写入——
        # 旧写法内层条件 `args.rebuild or args.only == "graph"` 让默认运行一个节点都不写，
        # 与 docstring「抽取→写库」不符。--rebuild 只额外负责 wipe，语义不变。
        from cookrag.ingest.graph import Neo4jWriter
        w = Neo4jWriter(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
        try:
            w.init_schema()
            if args.rebuild:
                w.wipe()
            n_dish = w.write_dishes(extract_dishes())
            wrote = w.write_triples(triples)
            report["write"] = {"dishes": n_dish, "relations": wrote,
                               "rebuilt": bool(args.rebuild)}
        finally:
            w.close()

    if args.only in (None, "community", "graph"):
        stat = detect_with_stats(triples, df_ratio=s.retrieval_cfg.get("graph", {})
                                 .get("stoplist_df_ratio", 0.20))
        hier = build_hierarchy_with_l0_ids(stat["communities"])
        report["community"] = {
            "n_l0": len(hier["L0"]), "n_l1": len(hier["L1"]), "n_l2": len(hier["L2"]),
            "modularity": stat["modularity"], "gamma": stat["gamma"],
            "max_share": stat["max_share"], "n_common": stat["n_common"],
            "common": stat["common"][:20],
        }
        proc = s.processed_dir
        (proc / "communities.json").write_text(
            json.dumps({"stats": {k: v for k, v in stat.items() if k != "common"},
                        "hierarchy": hier}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        summaries = await summarize_all(hier, use_llm=not args.skip_llm)
        stats = (summaries.pop("_stats", [{}]) or [{}])[0]
        report["summaries"] = {
            "stats": stats,
            "n_l1": len(summaries.get("L1") or []),
            "n_l2": len(summaries.get("L2") or []),
            "l1_llm": sum(1 for r in (summaries.get("L1") or []) if r.get("source") == "llm"),
            "l2_llm": sum(1 for r in (summaries.get("L2") or []) if r.get("source") == "llm"),
        }
        report["vectors"] = build_vectors(hier, summaries)
        if args.only == "graph":
            _write_communities(triples, hier, summaries, report)

    # 校验
    if not args.skip_verify:
        from cookrag.graph.verify import verify_graph, verify_provenance, verify_summaries
        report["verify"] = {
            "provenance": verify_provenance(triples),
            "summaries": verify_summaries(),
            "normalize_merges": len(load_merge_log()),
        }
        if args.only is None or args.only == "graph":
            report["verify"]["graph"] = verify_graph(triples)
            # 库里的关系类型必须全部落在白名单内（rel_types 校验入口）
            try:
                from cookrag.ingest.graph import rel_types
                actual = rel_types(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
                report["verify"]["graph_rel_types"] = {
                    "actual": actual,
                    "outside_whitelist": [r for r in actual
                                          if not schema.is_whitelisted(r)],
                }
            except Exception as exc:  # noqa: BLE001
                report["verify"]["graph_rel_types"] = {"error": str(exc)[:120]}

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out = ROOT / "reports" / f"graph_build_{report['ts']}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["report_path"] = str(out)
    return report


def _write_communities(triples: list[dict], hier, summaries, report) -> None:
    s = get_settings()
    from cookrag.ingest.graph import Neo4jWriter
    w = Neo4jWriter(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
    try:
        report["communities_write"] = w.write_communities(hier, summaries)
    finally:
        w.close()


def _by(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r["rel_type"]] = out.get(r["rel_type"], 0) + 1
    return out


def _verify_failures(verify: dict) -> list[str]:
    """收集 report["verify"] 里失败的子检查（pass=False 或白名单越界）。"""
    out: list[str] = []
    for key, val in (verify or {}).items():
        if not isinstance(val, dict):
            continue
        if val.get("pass") is False:
            out.append(f"{key}: pass=False {val.get('error') or val.get('check') or ''}")
        if key == "graph_rel_types" and val.get("outside_whitelist"):
            out.append(f"graph_rel_types: 越界关系 {val['outside_whitelist']}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--only", choices=["extract", "community", "graph"], default=None)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()
    report = asyncio.run(run(args))
    print(json.dumps(report, ensure_ascii=False, indent=1)[:4000])
    # DECISION: verify 失败必须非零退出，否则 CI/Makefile 会把假绿灯当通过。
    failures = _verify_failures(report.get("verify") or {})
    if failures:
        print(f"[build_graph] VERIFY FAILED: {'; '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
