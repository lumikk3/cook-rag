"""局部图检索（方案 5.2）：约束求解 + 两跳证据 + 替代。

打分只调用 `graph_store.local_score`，Neo4j 与内存后端共用同一套函数，
避免两边结果不一致。
"""
from __future__ import annotations

from ..common.logging import get_logger
from ..common.models import Filters
from ..graph import schema
from .graph_store import LinkedEntities, LocalResult

log = get_logger("graph.local")


def resolve_terms(filters: Filters, linked: LinkedEntities) -> dict[str, list[str]]:
    """把「意图实体」和「问句里链接到的实体」合成一次查询条件。"""
    include = list(dict.fromkeys([*(filters.include_ingredients or []), *linked.ingredients]))
    exclude = list(dict.fromkeys(list(filters.exclude_ingredients or [])))
    tools = list(dict.fromkeys([*(filters.tools or []), *linked.tools]))
    return {
        "include": include,
        "exclude": exclude,
        "tools": tools,
        "techniques": list(linked.techniques),
        "categories": list(filters.category or linked.categories),
        "flavors": list(linked.flavors),
    }


def local_retrieve(store, filters: Filters, linked: LinkedEntities,
                   cfg: dict, top_k: int = 50, evidence_limit: int = 50) -> LocalResult:
    terms = resolve_terms(filters, linked)
    if not (terms["include"] or terms["tools"] or terms["techniques"]
            or terms["categories"] or terms["flavors"]):
        return LocalResult(backend=getattr(store, "backend", "memory"),
                           notes=["图通道：没有可链接的实体，本轮跳过（不再用整句匹配节点名）"])
    res = store.local_search(linked, terms["include"], terms["exclude"], terms["tools"],
                             terms["techniques"], terms["categories"], k=top_k)
    dish_ids = list(res.dish_scores)[:10]
    wl_cfg = cfg.get("whitelist")
    evidence = store.evidence_for(
        dish_ids, limit=evidence_limit,
        whitelist=tuple(str(x) for x in wl_cfg) if wl_cfg else None)
    # 有食材条件的菜标为 pinned：融合后要保证它们出现在前 5
    if terms["include"]:
        res.pinned = [d for d in res.pinned if res.matched.get(d)]
    res.evidence = evidence
    res.hops = {d: 1 for d in dish_ids}
    if res.backend == "memory" and not hasattr(store, "uses"):
        res.notes.append("graph_backend=memory")
    return res


def substitute_evidence(store, terms: list[str], limit: int = 10) -> list[dict]:
    """替代查询：SUBSTITUTE_OF 边，方向是 a 可替代 b（a 是替代品）。"""
    got = store.substitutes(terms, limit=limit)
    for row in got:
        row["rel"] = schema.SUBSTITUTE_OF
        row["relation_zh"] = schema.REL_ZH[schema.SUBSTITUTE_OF]
    return got
