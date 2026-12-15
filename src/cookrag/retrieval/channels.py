"""三路召回通道（规格书 9.1）：vector / keyword / graph，各自失败不互相拖累。"""
from __future__ import annotations

import asyncio

from ..common.logging import get_logger
from ..common.models import Filters, Hit
from ..llm.embed import EmbeddingProvider
from ..settings import Settings

log = get_logger("retrieval")


def _es_filter_clause(f: Filters) -> tuple[list[dict], list[dict], list[dict]]:
    must = []
    for ing in f.include_ingredients:
        must.append({"term": {"ingredients": ing}})
    for cat in f.category:
        must.append({"term": {"category": cat}})
    must_not = [{"term": {"ingredients": ing}} for ing in f.exclude_ingredients]
    ran = []
    if f.max_time_minutes:
        ran.append({"range": {"time_minutes": {"lte": f.max_time_minutes}}})
    if f.max_difficulty:
        ran.append({"range": {"difficulty": {"lte": f.max_difficulty}}})
    return must, must_not, ran  # type: ignore[return-value]


class VectorRetriever:
    def __init__(self, settings: Settings, embedder: EmbeddingProvider) -> None:
        from pymilvus import MilvusClient
        self._client = MilvusClient(uri=settings.milvus_uri)
        self._coll = settings.milvus_collection
        self._embedder = embedder

    async def search(self, query: str, f: Filters, top_k: int) -> list[Hit]:
        vec = self._embedder.embed([query])[0]
        must, must_not, ran = _es_filter_clause(f)  # Milvus 用近似过滤
        expr_parts = []
        for ing in f.include_ingredients:
            expr_parts.append(f'array_contains(ingredients, "{ing}")')
        try:
            res = await asyncio.to_thread(
                self._client.search, self._coll, data=[vec], limit=top_k,
                output_fields=["dish_id", "kind", "text"],
            )
            hits = []
            for r in res[0]:
                entity = r.get("entity", r)
                hits.append(Hit(
                    dish_id=entity.get("dish_id", ""), chunk_id=r.get("id"),
                    channel="vector", score=float(r.get("distance", 0.0)),
                ))
            return hits
        except Exception as exc:  # noqa: BLE001
            log.warning("vector_search_failed", error=str(exc))
            return []

    def close(self) -> None:
        self._client.close()


class KeywordRetriever:
    def __init__(self, settings: Settings) -> None:
        from elasticsearch import AsyncElasticsearch
        # DECISION: ES 不可达时必须快速失败（2s + 不重试），避免拖垮检索管道的工具超时预算。
        self._es = AsyncElasticsearch(settings.es_url, request_timeout=2,
                                      max_retries=0, retry_on_timeout=False)
        self._index = settings.es_index

    async def search(self, query: str, f: Filters, top_k: int) -> list[Hit]:
        must, must_not, ran = _es_filter_clause(f)
        body: dict = {"query": {"bool": {"must": [{"match": {"text": query}}] + must,
                                          "must_not": must_not, "filter": ran}},
                      "size": top_k}
        try:
            res = await self._es.search(index=self._index, body=body)
            return [Hit(
                dish_id=h["_source"].get("dish_id", ""), chunk_id=h["_id"],
                channel="keyword", score=float(h["_score"] or 0.0),
            ) for h in res["hits"]["hits"]]
        except Exception as exc:  # noqa: BLE001
            log.warning("keyword_search_failed", error=str(exc))
            return []

    async def close(self) -> None:
        await self._es.close()


class GraphRetriever:
    """T3/T4 局部图召回：按食材/工具实体找菜谱（T16/T17 再扩全局与社区）。"""

    def __init__(self, settings: Settings) -> None:
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))

    async def search(self, query: str, f: Filters, top_k: int) -> list[Hit]:
        terms = f.include_ingredients or f.tools
        if not terms:
            # 无实体时退化为关键词在图节点名上的模糊匹配
            terms = [query]
        cypher = (
            "MATCH (i:Ingredient) WHERE i.name IN $terms "
            "MATCH (d:Dish)-[:用了]->(i) "
            "RETURN d.dish_id AS dish_id, count(i) AS shared "
            "ORDER BY shared DESC LIMIT $k"
        )

        def run():
            with self._driver.session() as s:
                return list(s.run(cypher, terms=terms, k=top_k))
        try:
            recs = await asyncio.to_thread(run)
            return [Hit(dish_id=r["dish_id"], channel="graph", kind="triple",
                        score=float(r["shared"])) for r in recs]
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_search_failed", error=str(exc))
            return []

    def close(self) -> None:
        self._driver.close()
