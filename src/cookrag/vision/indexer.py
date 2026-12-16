"""图片索引（方案 6.3）：Milvus `rag_dish_images_v1` + ES `recipe_images_v1`。

独立于文本集合，不动现有 2962 块的 mapping。两库都以 image_id 为主键，dish_id 与三库对齐。
"""
from __future__ import annotations

from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings
from .encoder import DIM, get_encoder

log = get_logger("vision.indexer")


def _vcfg() -> dict[str, Any]:
    return get_settings().vision_cfg.get("vision", {})


class ImageVectorStore:
    def __init__(self) -> None:
        from pymilvus import MilvusClient

        s = get_settings()
        cfg = _vcfg()
        self.collection = str(cfg.get("milvus_collection", "rag_dish_images_v1"))
        self._client = MilvusClient(uri=s.milvus_uri)
        self._ensure()

    def _ensure(self) -> None:
        from pymilvus import DataType

        c = self._client
        if c.has_collection(self.collection):
            return
        schema = c.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("image_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("dish_id", DataType.VARCHAR, max_length=512)
        schema.add_field("kind", DataType.VARCHAR, max_length=32)
        schema.add_field("path", DataType.VARCHAR, max_length=1024)
        schema.add_field("caption", DataType.VARCHAR, max_length=65535)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=DIM)
        idx = c.prepare_index_params()
        idx.add_index(field_name="embedding", index_type="HNSW", metric_type="COSINE",
                      params={"M": 16, "efConstruction": 200})
        c.create_collection(self.collection, schema=schema, index_params=idx)
        log.info("vision_collection_created", collection=self.collection, dim=DIM)

    def upsert(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        self._client.upsert(self.collection, rows)
        try:
            self._client.flush(self.collection)
        except Exception:  # noqa: BLE001
            pass
        return len(rows)

    def search(self, vector: list[float], top_k: int = 5,
               exclude_image_ids: set[str] | None = None) -> list[dict]:
        # 评估要做留一图：把 query 图自己从结果里摘掉，否则自匹配得分≈1.0，
        # 端到端准确率会被自匹配虚抬到 100%（踩过）
        limit = top_k + (len(exclude_image_ids) if exclude_image_ids else 0)
        res = self._client.search(self.collection, data=[vector], limit=limit,
                                  output_fields=["image_id", "dish_id", "kind", "path", "caption"])
        out: list[dict] = []
        for hits in res:
            for h in hits:
                ent = h.get("entity") or {}
                iid = ent.get("image_id")
                if exclude_image_ids and iid in exclude_image_ids:
                    continue
                out.append({"image_id": iid, "dish_id": ent.get("dish_id"),
                            "kind": ent.get("kind"), "path": ent.get("path"),
                            "caption": ent.get("caption"),
                            "score": float(h.get("distance") or 0.0)})
                if len(out) >= top_k:
                    return out
        return out

    def search_by_text(self, text: str, top_k: int = 5) -> list[dict]:
        vec = get_encoder().encode_texts([text])[0]
        return self.search(vec, top_k)

    def search_dishes(self, vector: list[float], top_k: int = 5,
                      images: int = 24,
                      exclude_image_ids: set[str] | None = None) -> list[dict]:
        """按菜聚合：一个菜常有多张图，取「最高分×0.7 + 次高分×0.3」，比单图 max 稳。"""
        hits = self.search(vector, top_k=images, exclude_image_ids=exclude_image_ids)
        groups: dict[str, list[float]] = {}
        keep: dict[str, dict] = {}
        for h in hits:
            did = h.get("dish_id")
            if not did:
                continue
            groups.setdefault(did, []).append(float(h.get("score") or 0.0))
            keep.setdefault(did, h)
        out: list[dict] = []
        for did, scores in groups.items():
            scores.sort(reverse=True)
            agg = scores[0] if len(scores) == 1 else 0.7 * scores[0] + 0.3 * scores[1]
            out.append({**keep[did], "score": round(agg, 6), "images": len(scores)})
        out.sort(key=lambda x: -x["score"])
        return out[:top_k]

    def count(self) -> int:
        """get_collection_stats().row_count 在未 load 时恒为 0（pymilvus 的坑），
        改用 count(*) 聚合查询拿真实条数。"""
        try:
            r = self._client.query(self.collection, filter="image_id != ''",
                                   output_fields=["count(*)"])
            if r:
                return int(r[0].get("count(*)", 0))
        except Exception:  # noqa: BLE001
            pass
        return int(self._client.get_collection_stats(self.collection).get("row_count", 0))

    def drop(self) -> None:
        if self._client.has_collection(self.collection):
            self._client.drop_collection(self.collection)

    def close(self) -> None:
        self._client.close()


class ImageKeywordStore:
    """ES 侧镜像：支撑「文字找图」（如「红色汤菜」）与按菜查图。"""

    def __init__(self) -> None:
        from elasticsearch import Elasticsearch

        s = get_settings()
        self.index = str(_vcfg().get("es_index", "recipe_images_v1"))
        self._es = Elasticsearch(s.es_url, request_timeout=30)
        self._ensure()

    def _ensure(self) -> None:
        if self._es.indices.exists(index=self.index):
            return
        try:
            self._es.indices.create(index=self.index, mappings={
                "properties": {
                    "image_id": {"type": "keyword"},
                    "dish_id": {"type": "keyword"},
                    "kind": {"type": "keyword"},
                    "path": {"type": "keyword"},
                    "caption": {"type": "text", "analyzer": "ik_max_word"},
                }})
        except Exception:  # noqa: BLE001 （无 IK 时退 standard）
            self._es.indices.create(index=self.index, mappings={
                "properties": {
                    "image_id": {"type": "keyword"},
                    "dish_id": {"type": "keyword"},
                    "kind": {"type": "keyword"},
                    "path": {"type": "keyword"},
                    "caption": {"type": "text", "analyzer": "standard"},
                }})

    def upsert(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        ops: list[dict] = []
        for r in rows:
            ops.append({"index": {"_index": self.index, "_id": r["image_id"]}})
            ops.append({"image_id": r["image_id"], "dish_id": r["dish_id"], "kind": r.get("kind"),
                        "path": r.get("path"), "caption": r.get("caption") or ""})
        self._es.bulk(operations=ops, refresh=False)
        return len(rows)

    def refresh(self) -> None:
        try:
            self._es.indices.refresh(index=self.index)
        except Exception:  # noqa: BLE001
            pass

    def search(self, text: str, top_k: int = 5) -> list[dict]:
        try:
            res = self._es.search(index=self.index, size=top_k,
                                  query={"match": {"caption": {"query": text}}})
        except Exception as exc:  # noqa: BLE001
            log.warning("vision_es_search_failed", error=str(exc)[:100])
            return []
        return [{**h["_source"], "score": h["_score"]} for h in res["hits"]["hits"]]

    def count(self) -> int:
        try:
            self._es.indices.refresh(index=self.index)
            return int(self._es.count(index=self.index)["count"])
        except Exception:  # noqa: BLE001
            return 0


def get_image_store() -> ImageVectorStore:
    return ImageVectorStore()
