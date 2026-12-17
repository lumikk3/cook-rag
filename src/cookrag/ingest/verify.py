"""三库一致性校验（规格 3.5 / T3 验收）：milvus / es / neo4j 的 dish_id 集合一致。

tips/* 知识文档按图构建的设计不入 Neo4j（见 graph/extract.py），与图库比对时剔除；
Milvus 与 ES 之间仍按全量比对。

任一库不可用时标注 unavailable / degraded，不因「缺库」本身失败；但**已连通的库之间
必须两两相等**（ES 未下载时只断言 milvus == neo4j）。

退出码语义（DECISION）：
- 0：已连通的库全部一致；或连通的库不足 2 个（无可比对，按「无法判定」豁免，打印 degraded 警示）；
- 1：至少两个库连通但集合不相等（含主库有数据而 ES 取到空集这类真差异）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("ingest.verify")

# DECISION: parse_warnings 降级解析阈值——「ingredients/steps 为空」的文档占比 >5% 判失败。
# time_minutes/servings 未抽到属常见缺失，只统计不计入失败。
WARN_FAIL_RATIO = 0.05


def _milvus_ids(s) -> tuple[set[str], bool]:
    try:
        from pymilvus import Collection, connections, utility
        # DECISION: 用独立 alias，避免 disconnect 掉 MilvusClient（build_index 复用本函数
        # 做 prune 时可能与客户端共用 "default" 别名）正在用的连接。
        alias = "cookrag_verify"
        connections.connect(alias=alias, uri=s.milvus_uri)
        try:
            if not utility.has_collection(s.milvus_collection, using=alias):
                return set(), True
            col = Collection(s.milvus_collection, using=alias)
            col.load()
            # DECISION: 单次 query 窗口上限 offset+limit=16384，按 limit 截断会让
            # chunk 超量后 dish_id 集合不全 → 用 query_iterator 游标拉全量。
            ids: set[str] = set()
            it = col.query_iterator(expr="dish_id != ''", output_fields=["dish_id"],
                                    batch_size=1000)
            try:
                while True:
                    rows = it.next()
                    if not rows:
                        break
                    ids.update(r["dish_id"] for r in rows if r.get("dish_id"))
            finally:
                it.close()
            return ids, True
        finally:
            connections.disconnect(alias)
    except Exception as exc:  # noqa: BLE001
        log.warning("milvus_verify_unavailable", err=str(exc)[:120])
        return set(), False


def _neo4j_ids(s) -> tuple[set[str], bool]:
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
        try:
            with driver.session() as sess:
                rec = sess.run("MATCH (d:Dish) RETURN collect(d.dish_id) AS ids").single()
                return set(rec["ids"]) if rec else set(), True
        finally:
            driver.close()
    except Exception as exc:  # noqa: BLE001
        log.warning("neo4j_verify_unavailable", err=str(exc)[:120])
        return set(), False


def _es_ids(s) -> tuple[set[str], bool]:
    async def _q() -> tuple[set[str], bool]:
        from elasticsearch import AsyncElasticsearch
        client = AsyncElasticsearch(s.es_url, request_timeout=30, max_retries=0,
                                    retry_on_timeout=False)
        scroll_id: str | None = None
        try:
            # DECISION: 单页截断会让 chunk 超量后 ID 集合不全 →
            # scroll 循环取全量（一次性全量扫描，无需 search_after + PIT 的稳定性处理）。
            ids: set[str] = set()
            # _source 不在 elasticsearch-py 8.13 的 search 签名里，运行时虽被透传，
            # 但 mypy 会报未知参数；source_includes 是等价且有类型声明的写法。
            resp = await client.search(index=s.es_index, size=1000, scroll="2m",
                                       source_includes=["dish_id"])
            scroll_id = resp.get("_scroll_id")
            while True:
                hits = resp.get("hits", {}).get("hits", [])
                if not hits:
                    break
                ids.update(h["_source"]["dish_id"] for h in hits
                           if h.get("_source", {}).get("dish_id"))
                resp = await client.scroll(scroll_id=scroll_id, scroll="2m")
                scroll_id = resp.get("_scroll_id")
            return ids, True
        except Exception as exc:  # noqa: BLE001
            log.warning("es_verify_unavailable", err=str(exc)[:120])
            return set(), False
        finally:
            if scroll_id:
                try:
                    await client.clear_scroll(scroll_id=scroll_id)
                except Exception:  # noqa: BLE001
                    pass
            await client.close()
    return asyncio.run(_q())


def _es_reachable(s) -> bool:
    import httpx
    async def _p() -> bool:
        try:
            async with httpx.AsyncClient(timeout=2) as c:
                r = await c.get(s.es_url)
                return r.status_code < 500
        except Exception:  # noqa: BLE001
            return False
    return asyncio.run(_p())


def _dish_only(ids: set[str]) -> set[str]:
    """剔除 tips/* 知识文档。

    DECISION: 图构建按设计不建 tips 节点（见 graph/extract.py），而 Milvus/ES 收录 tips
    作为知识文档；若直接拿全量与 Neo4j 比对，`make post-fix` 会永远失败。故与图比对时
    只看 dishes/*，Milvus 与 ES 之间仍按全量比对（tips 是否同时入两库也要能发现）。
    """
    return {i for i in ids if not i.startswith("tips/")}


def consistency() -> dict:
    s = get_settings()
    milvus, m_ok = _milvus_ids(s)
    neo4j, n_ok = _neo4j_ids(s)
    es, e_ok = _es_ids(s)
    es_available = e_ok or _es_reachable(s)
    available = {"milvus": m_ok, "neo4j": n_ok, "es": es_available}
    counts = {"milvus": len(milvus), "es": len(es), "neo4j": len(neo4j)}
    counts_dishes = {"milvus": len(_dish_only(milvus)), "es": len(_dish_only(es)),
                     "neo4j": len(neo4j)}
    # 取到集合的库两两比较；degraded 也照比（任务：ES 不可用时 milvus vs neo4j 必须断言）
    sets: dict[str, set[str]] = {}
    if m_ok:
        sets["milvus"] = milvus
    if n_ok:
        sets["neo4j"] = neo4j
    if es_available:
        sets["es"] = es
    compared: dict[str, bool] = {}
    if "milvus" in sets and "es" in sets:
        compared["milvus==es"] = sets["milvus"] == sets["es"]
    for a in ("milvus", "es"):
        if a in sets and "neo4j" in sets:
            # 与图库比对时剔除 tips/*：图不建 tips 节点（见 _dish_only）
            compared[f"{a}==neo4j"] = _dish_only(sets[a]) == _dish_only(sets["neo4j"])
    if compared:
        # 全部两两相等，且至少一个库有数据（全空 = 还没建索引，不算一致）
        consistent = all(compared.values()) and any(sets.values())
    else:
        consistent = False  # 没有两个库可比 → 无法判定
    milvus_d, neo4j_d = _dish_only(milvus), _dish_only(neo4j)
    return {
        "counts": counts,
        "counts_dishes": counts_dishes,
        "available": available,
        "milvus_eq_neo4j": m_ok and n_ok and milvus_d == neo4j_d,
        "es_available": es_available,
        "compared": compared,
        "consistent": consistent,
        "milvus_neo4j_overlap": len(milvus_d & neo4j_d) if (m_ok and n_ok) else -1,
        "only_in_milvus": len(milvus_d - neo4j_d) if (m_ok and n_ok) else -1,
        "only_in_neo4j": len(neo4j_d - milvus_d) if (m_ok and n_ok) else -1,
        "degraded": not (m_ok and n_ok and es_available),
    }


def warnings_report(recipes: list[dict] | None = None) -> dict:
    """消费 recipes 的 parse_warnings：降级解析（ingredients/steps 为空）占比超阈值即失败。"""
    if recipes is None:
        s = get_settings()
        path = s.processed_dir / "recipes.jsonl"
        if not path.exists():
            return {"check": "parse_warnings", "error": "recipes.jsonl 不存在",
                    "pass": False}
        recipes = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    recipes.append(json.loads(line))
    total = len(recipes)
    degraded = 0
    reasons: Counter = Counter()
    for r in recipes:
        ws = r.get("parse_warnings") or []
        structural = [w for w in ws if "为空" in w]
        if structural:
            degraded += 1
            for w in structural:
                reasons[w.split("：")[0]] += 1
    ratio = degraded / total if total else 0.0
    return {
        "check": "parse_warnings",
        "total": total,
        "degraded_docs": degraded,
        "ratio": round(ratio, 4),
        "threshold": WARN_FAIL_RATIO,
        "by_reason": dict(reasons),
        "pass": ratio <= WARN_FAIL_RATIO,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consistency", action="store_true")
    ap.add_argument("--warnings", action="store_true",
                    help="校验 recipes.jsonl 的 parse_warnings 占比（降级解析门禁）")
    args = ap.parse_args()
    rc = 0
    if args.consistency:
        c = consistency()
        print(json.dumps(c, ensure_ascii=False, indent=2))
        print(f"milvus={c['counts']['milvus']} es={c['counts']['es']} "
              f"neo4j={c['counts']['neo4j']} degraded={c['degraded']}")
        cd_ = c["counts_dishes"]
        print(f"dishes: milvus={cd_['milvus']} es={cd_['es']} neo4j={cd_['neo4j']} "
              f"(tips/* 不计入与图库的比对)")
        n_avail = sum(1 for v in c["available"].values() if v)
        if c["consistent"]:
            pass  # 已连通的库全部一致
        elif n_avail < 2:
            # DECISION: 一个库都没连上（或仅 1 个）时无可比对，豁免退出 0，
            # 但必须醒目提示 degraded，避免「全挂了还绿灯」被误读成一致。
            print("[verify] DEGRADED: 连通的库 <2 个，无法比对，按无法判定豁免(exit 0)；"
                  "请检查服务后重跑", file=sys.stderr)
        else:
            rc = 1
    if args.warnings:
        w = warnings_report()
        print(json.dumps(w, ensure_ascii=False, indent=2))
        if not w.get("pass"):
            print(f"[verify] parse_warnings 降级解析占比 {w.get('ratio')} "
                  f"> 阈值 {w.get('threshold')}：降级文档 {w.get('degraded_docs')}/{w.get('total')}，"
                  f"原因 {w.get('by_reason')}", file=sys.stderr)
            rc = 1
    if not (args.consistency or args.warnings):
        ap.print_help()
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
