"""三库索引写入（规格书 8 / T3）：Milvus 向量、ES 关键词、Neo4j 图谱。

按 dish_id 幂等：先删该 dish 旧数据，再写新数据。三库 dish_id 一致。
"""
from __future__ import annotations

from typing import Any

from ..common.logging import get_logger
from ..common.models import Chunk, Recipe
from ..llm.embed import DIM

log = get_logger("indexer")


# ---------- Milvus 向量库 ----------
class VectorIndexer:
    def __init__(self, uri: str, collection: str, dim: int = DIM) -> None:
        from pymilvus import MilvusClient
        self._client = MilvusClient(uri=uri)
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from pymilvus import DataType
        client = self._client
        if client.has_collection(self.collection):
            return
        schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("dish_id", DataType.VARCHAR, max_length=512)
        schema.add_field("kind", DataType.VARCHAR, max_length=32)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)
        index_params = client.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type="HNSW",
                               metric_type="COSINE", params={"M": 16, "efConstruction": 200})
        client.create_collection(self.collection, schema=schema, index_params=index_params)
        log.info("milvus_collection_created", collection=self.collection, dim=self.dim)

    def upsert(self, dish_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        client = self._client
        client.delete(self.collection, filter=f'dish_id == "{dish_id}"')
        rows = []
        for c, vec in zip(chunks, embeddings, strict=True):
            rows.append({
                "chunk_id": c.chunk_id, "dish_id": c.dish_id, "kind": c.kind,
                "text": c.text, "embedding": vec, "parent_path": c.parent_path,
                "meta": c.meta,
            })
        if rows:
            client.insert(self.collection, rows)

    def count(self) -> int:
        return self._client.get_collection_stats(self.collection).get("row_count", 0)

    def close(self) -> None:
        self._client.close()


# ---------- Elasticsearch 关键词库 ----------
class KeywordIndexer:
    def __init__(self, url: str, index: str) -> None:
        from elasticsearch import Elasticsearch
        self._es = Elasticsearch(url, request_timeout=30)
        self.index = index
        self._name_index = index + "_names"
        self._ensure_indices()

    def _ensure_indices(self) -> None:
        self._ensure_chunk_index()
        self._ensure_name_index()

    def _ensure_chunk_index(self) -> None:
        es = self._es
        if es.indices.exists(index=self.index):
            return
        # IK 优先；环境缺 IK 时降级 standard（记录告警），保证可写入
        settings = {
            "analysis": {
                "analyzer": {
                    "ik_text": {"type": "custom", "tokenizer": "ik_max_word"},
                    "ik_smart_text": {"type": "custom", "tokenizer": "ik_smart"},
                }
            }
        }
        mappings = {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "dish_id": {"type": "keyword"},
                "kind": {"type": "keyword"},
                "text": {"type": "text", "analyzer": "ik_text", "search_analyzer": "ik_smart_text"},
                "ingredients": {"type": "keyword"},
                "category": {"type": "keyword"},
                "time_minutes": {"type": "integer"},
                "difficulty": {"type": "integer"},
                "parent_path": {"type": "keyword"},
            }
        }
        try:
            es.indices.create(index=self.index, settings=settings, mappings=mappings)
            log.info("es_index_created", index=self.index, analyzer="ik")
        except Exception as exc:  # noqa: BLE001
            log.warning("es_ik_unavailable_fallback_standard", error=str(exc))
            mappings2 = dict(mappings)
            mappings2["properties"]["text"] = {"type": "text", "analyzer": "standard"}
            es.indices.create(index=self.index, mappings=mappings2)

    def _ensure_name_index(self) -> None:
        es = self._es
        if es.indices.exists(index=self._name_index):
            return
        es.indices.create(index=self._name_index, mappings={
            "properties": {
                "dish_id": {"type": "keyword"},
                "name": {"type": "text", "analyzer": "ik_max_word"},
                "display_name": {"type": "keyword"},
                "suggest": {"type": "completion"},
            }
        })

    def upsert(self, recipe: Recipe, chunks: list[Chunk]) -> None:
        es = self._es
        es.delete_by_query(index=self.index, q=f'dish_id:"{recipe.dish_id}"',
                           conflicts="proceed", refresh=False)
        ing_names = [i.name for i in recipe.ingredients]
        for c in chunks:
            doc = {
                "chunk_id": c.chunk_id, "dish_id": c.dish_id, "kind": c.kind,
                "text": c.text, "ingredients": ing_names, "category": recipe.category,
                "time_minutes": recipe.time_minutes, "difficulty": recipe.difficulty,
                "parent_path": c.parent_path,
            }
            es.index(index=self.index, id=c.chunk_id, document=doc)
        # autocomplete 菜名
        es.index(index=self._name_index, id=recipe.dish_id, document={
            "dish_id": recipe.dish_id, "name": recipe.name,
            "display_name": recipe.display_name,
            "suggest": {"input": [recipe.name, recipe.display_name]},
        })

    def count(self) -> int:
        return self._es.count(index=self.index)["count"]

    def close(self) -> None:
        self._es.close()


# ---------- 编排：Milvus / ES 两库写一份菜谱 ----------
# DECISION: 图不在逐菜写入。`graph/extract.py` v2 一套抽取要跨菜做别名判定与停用词统计，
# 逐条写必然又分裂成两套口径（历史上 3472 vs 3483 就是这么来的），因此图统一走
# `scripts/build_graph.py` 批量重建，这里只保留 Milvus / ES。
def index_recipe(
    recipe: Recipe,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    vec: VectorIndexer,
    kw: KeywordIndexer | None,
    graph: Any = None,
) -> dict[str, Any]:
    vec.upsert(recipe.dish_id, chunks, embeddings)
    if kw is not None:
        kw.upsert(recipe, chunks)
    return {"dish_id": recipe.dish_id, "chunks": len(chunks),
            "keyword_indexed": kw is not None,
            "graph": "deferred→scripts/build_graph.py" if graph is not None else None}
