"""Neo4j 图写入（方案 4.6 / 决策 D1）。

DECISION: 图写入从 `ingest/indexer.py` 拆出来，统一由 `graph/extract.py` v2 的三元组驱动。
`index_recipe` 只负责 Milvus / ES，避免再出现「两套抽取、两套计数」的口径分裂。
关系类型只能拼字符串（Neo4j 不支持参数化类型），所以统一从 `graph/schema.py` 的白名单取，
并在写入前断言，杜绝把未登记的关系写进库。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..common.logging import get_logger
from ..graph import schema
from ..graph.community import community_id

log = get_logger("graph")


class Neo4jWriter:
    """批量写入 + 幂等重建。节点主键按标签区分（Ingredient 用 norm）。"""

    def __init__(self, uri: str, user: str, password: str) -> None:
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self._driver.close()

    # ---- schema ----
    def init_schema(self) -> None:
        with self._driver.session() as s:
            for stmt in schema.CONSTRAINTS:
                s.run(stmt)

    def wipe(self) -> None:
        with self._driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")

    # ---- 节点 ----
    def write_dishes(self, dishes: list[dict]) -> int:
        cypher = (
            "UNWIND $rows AS row "
            "MERGE (d:Dish {dish_id: row.dish_id}) "
            "SET d.name=row.name, d.display_name=row.display_name, d.category=row.category, "
            "    d.is_dish=row.is_dish, d.time_minutes=row.time_minutes, "
            "    d.difficulty=row.difficulty, d.servings=row.servings, "
            "    d.source_path=row.source_path, d.sha256=row.sha256"
        )
        with self._driver.session() as s:
            s.run(cypher, rows=dishes)
        return len(dishes)

    # ---- 边 ----
    def write_triples(self, triples: list[dict], batch_size: int = 400) -> dict[str, int]:
        groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for t in triples:
            rel = t["rel_type"]
            if not schema.is_whitelisted(rel):
                continue
            groups[(rel, t["head_type"], t["tail_type"])].append(t)
        counts: dict[str, int] = {}
        with self._driver.session() as s:
            for (rel, _head_type, tail_type), rows in groups.items():
                if rel in (schema.SUBSTITUTE_OF,):
                    cypher = (
                        f"UNWIND $rows AS row "
                        f"MERGE (a:{schema.INGREDIENT} {{norm: row.head}}) "
                        f"MERGE (b:{schema.INGREDIENT} {{norm: row.tail}}) "
                        f"MERGE (a)-[r:{rel}]->(b) "
                        f"SET r.chunk_id=row.chunk_id, r.evidence=row.evidence, "
                        f"    r.dish_id=row.dish_id, r.ratio=row.props.ratio, "
                        f"    r.note=row.props.note, r.source=row.props.source"
                    )
                elif rel == schema.ALIAS_OF:
                    cypher = (
                        f"UNWIND $rows AS row "
                        f"MATCH (a:{schema.DISH} {{dish_id: row.head}}) "
                        f"MATCH (b:{schema.DISH} {{dish_id: row.tail}}) "
                        f"MERGE (a)-[r:{rel}]->(b) "
                        f"SET r.chunk_id=row.chunk_id, r.evidence=row.evidence"
                    )
                elif rel == schema.USES:
                    cypher = (
                        f"UNWIND $rows AS row "
                        f"MATCH (d:{schema.DISH} {{dish_id: row.head}}) "
                        f"MERGE (i:{schema.INGREDIENT} {{norm: row.tail}}) "
                        f"SET i.name=coalesce(row.props.name, i.name), "
                        f"    i.display=coalesce(row.props.name, i.display), "
                        f"    i.aliases=row.props.aliases "
                        f"MERGE (d)-[r:{rel}]->(i) "
                        f"SET r.chunk_id=row.chunk_id, r.evidence=row.evidence, "
                        f"    r.amount=row.props.amount, r.unit=row.props.unit, "
                        f"    r.group=row.props.group, r.weight=row.props.weight"
                    )
                elif rel == schema.USES_TECHNIQUE:
                    cypher = (
                        f"UNWIND $rows AS row "
                        f"MATCH (d:{schema.DISH} {{dish_id: row.head}}) "
                        f"MERGE (k:{schema.TECHNIQUE} {{name: row.tail}}) "
                        f"MERGE (d)-[r:{rel}]->(k) "
                        f"SET r.chunk_id=row.chunk_id, r.evidence=row.evidence, "
                        f"    r.step_index=row.props.step_index"
                    )
                else:
                    label = {schema.INGREDIENT: schema.INGREDIENT,
                             schema.TOOL: schema.TOOL,
                             schema.CATEGORY: schema.CATEGORY,
                             schema.FLAVOR: schema.FLAVOR,
                             schema.DISH: schema.DISH}.get(tail_type, schema.CATEGORY)
                    cypher = (
                        f"UNWIND $rows AS row "
                        f"MATCH (d:{schema.DISH} {{dish_id: row.head}}) "
                        f"MERGE (e:{label} {{name: row.tail}}) "
                        f"MERGE (d)-[r:{rel}]->(e) "
                        f"SET r.chunk_id=row.chunk_id, r.evidence=row.evidence"
                    )
                for i in range(0, len(rows), batch_size):
                    s.run(cypher, rows=rows[i:i + batch_size])
                counts[rel] = counts.get(rel, 0) + len(rows)
        return counts

    def write_communities(self, hierarchy: dict[str, list[list[str]]],
                          summaries: dict[str, list[dict]]) -> dict[str, int]:
        """写 Community 节点 + HAS_MEMBER / PARENT_COMMUNITY 两类边。"""
        rows: list[dict] = []
        members: list[dict] = []
        parents: list[dict] = []
        child_of: dict[str, str] = {}
        for level in schema.LEVELS:
            groups = hierarchy.get(level) or []
            sums = summaries.get(level) or []
            for idx, group in enumerate(groups):
                cid = community_id(group)
                meta = sums[idx] if idx < len(sums) else {}
                rows.append({
                    "community_id": cid, "level": level,
                    "summary": meta.get("summary", ""),
                    "degraded": bool(meta.get("summary_degraded")),
                    "member_count": len(group),
                    "algo_version": schema.SCHEMA_VERSION,
                })
                for did in group:
                    members.append({"community_id": cid, "dish_id": did})
                    if level == "L0":
                        child_of[did] = cid
                for did in group:
                    if level != "L0" and did in child_of:
                        parents.append({"child": child_of[did], "parent": cid})
        # L1 的父社区在 L2，用成员反查
        l1_groups = hierarchy.get("L1") or []
        l2_groups = hierarchy.get("L2") or []
        l1_ids = [community_id(g) for g in l1_groups]
        l2_ids = [community_id(g) for g in l2_groups]
        for i, l1 in enumerate(l1_groups):
            for j, l2 in enumerate(l2_groups):
                if set(l1) <= set(l2):
                    parents.append({"child": l1_ids[i], "parent": l2_ids[j]})
                    break
        with self._driver.session() as s:
            s.run(
                "UNWIND $rows AS row MERGE (m:Community {community_id: row.community_id}) "
                "SET m.level=row.level, m.summary=row.summary, m.degraded=row.degraded, "
                "    m.member_count=row.member_count, m.algo_version=row.algo_version",
                rows=rows,
            )
            s.run(
                "UNWIND $rows AS row MATCH (m:Community {community_id: row.community_id}) "
                "MATCH (d:Dish {dish_id: row.dish_id}) MERGE (m)-[:HAS_MEMBER]->(d)",
                rows=members,
            )
            s.run(
                "UNWIND $rows AS row MATCH (c:Community {community_id: row.child}) "
                "MATCH (p:Community {community_id: row.parent}) "
                "MERGE (c)-[:PARENT_COMMUNITY]->(p)",
                rows=parents,
            )
        return {"communities": len(rows), "members": len(members), "parents": len(parents)}

    # ---- 统计 ----
    def counts(self) -> dict[str, Any]:
        with self._driver.session() as s:
            nodes = s.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c").data()
            rels = s.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS c").data()
        return {"nodes": {r["label"]: r["c"] for r in nodes},
                "relations": {r["rel"]: r["c"] for r in rels}}


def rel_types(uri: str, user: str, password: str) -> list[str]:
    """校验用：库里实际出现的关系类型（必须全部命中白名单）。"""
    w = Neo4jWriter(uri, user, password)
    try:
        return sorted(w.counts()["relations"].keys())
    finally:
        w.close()
