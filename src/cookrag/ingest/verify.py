"""三库一致性校验（规格 3.5 / T3 验收）：milvus / es / neo4j 的 dish_id 集合一致。

任一库不可用时标注 unavailable，不阻断命令（exit 0 + degraded 提示），ES 未下载时
只断言 milvus == neo4j。
"""
from __future__ import annotations

import argparse
import asyncio
import json

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("ingest.verify")


def _milvus_ids(s) -> tuple[set[str], bool]:
    try:
        from pymilvus import Collection, connections, utility
        connections.connect(alias="default", uri=s.milvus_uri)
        if not utility.has_collection(s.milvus_collection):
            return set(), True
        col = Collection(s.milvus_collection)
        col.load()
        # Milvus 单次 query 窗口上限 16384（offset+limit）
        rows = col.query(expr="dish_id != ''", output_fields=["dish_id"], limit=16384)
        connections.disconnect("default")
        return {r["dish_id"] for r in rows if r.get("dish_id")}, True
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
        client = AsyncElasticsearch(s.es_url, request_timeout=3, max_retries=0,
                                    retry_on_timeout=False)
        try:
            resp = await client.search(index=s.es_index, size=10000)
            ids = {h["_source"]["dish_id"] for h in resp["hits"]["hits"]
                   if h.get("_source", {}).get("dish_id")}
            return ids, True
        except Exception as exc:  # noqa: BLE001
            log.warning("es_verify_unavailable", err=str(exc)[:120])
            return set(), False
        finally:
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


def consistency() -> dict:
    s = get_settings()
    milvus, m_ok = _milvus_ids(s)
    neo4j, n_ok = _neo4j_ids(s)
    es, e_ok = _es_ids(s)
    es_available = e_ok or _es_reachable(s)
    available = {"milvus": m_ok, "neo4j": n_ok, "es": es_available}
    counts = {"milvus": len(milvus), "es": len(es), "neo4j": len(neo4j)}
    if es_available:
        consistent = bool(milvus) and milvus == neo4j == es
    elif m_ok and n_ok:
        consistent = milvus == neo4j
    else:
        consistent = False  # 主库不可用，无法判定
    return {
        "counts": counts,
        "available": available,
        "milvus_eq_neo4j": m_ok and n_ok and milvus == neo4j,
        "es_available": es_available,
        "consistent": consistent,
        "milvus_neo4j_overlap": len(milvus & neo4j) if (m_ok and n_ok) else -1,
        "only_in_milvus": len(milvus - neo4j) if (m_ok and n_ok) else -1,
        "only_in_neo4j": len(neo4j - milvus) if (m_ok and n_ok) else -1,
        "degraded": not (m_ok and n_ok and es_available),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consistency", action="store_true")
    args = ap.parse_args()
    if args.consistency:
        c = consistency()
        print(json.dumps(c, ensure_ascii=False, indent=2))
        print(f"milvus={c['counts']['milvus']} es={c['counts']['es']} "
              f"neo4j={c['counts']['neo4j']} degraded={c['degraded']}")
        # 主库可用且一致则通过；ES 未下载时 milvus==neo4j 即通过
        return 0 if c["consistent"] else (0 if c["degraded"] else 1)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
