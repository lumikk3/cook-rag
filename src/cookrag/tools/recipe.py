"""菜谱工具：search_recipes / get_recipe_by_id / pool_recipes（规格书 5.4 / T6）。

DECISION: 结构化过滤（类目/用时/用料/忌口/素食）统一下沉到 `retrieval.pipeline`，
工具层只负责把结果整理成「菜名 + 元信息 + 引用」，避免两处过滤逻辑各写一套。
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

from ..common.logging import get_logger
from ..common.models import Citation, Filters, ToolResult
from ..settings import get_settings
from .registry import Tool

log = get_logger("tools.recipe")

# 荤料关键词：用户说「素菜/吃素」时用它把荤菜挡掉（鸡蛋不算荤，符合家常口径）
_MEAT = re.compile(r"(猪|牛|羊|鸡(?!蛋)|鸭|鹅|鱼|虾|蟹|贝|蛤|肉|排骨|培根|火腿|腊肠|香肠|内脏|肝|肚|鱿|墨鱼)")


# 菜谱表缓存：一轮对话里 _load_recipes 会被调 6+ 次（候选整理/快照/提示词/渲染），
# 每次全量解析 recipes.jsonl 纯属浪费。按 (路径, mtime) 缓存，语料重灌后 mtime 变了才重读。
# DECISION: 缓存的是同一个 dict 对象，调用方只读不写（读点均已确认），不再做深拷贝。
_recipes_cache: dict[str, tuple[float, dict[str, dict]]] = {}


def _load_recipes() -> dict[str, dict]:
    path: Path = get_settings().processed_dir / "recipes.jsonl"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    hit = _recipes_cache.get(str(path))
    if hit is not None and hit[0] == mtime:
        return hit[1]
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                out[r["dish_id"]] = r
            except json.JSONDecodeError:
                continue
    _recipes_cache[str(path)] = (mtime, out)
    return out


def is_dish(r: dict) -> bool:
    """tips/ 目录下是「油温判断技巧」这类知识块，没有用料和步骤，不能当菜推荐。"""
    cats = r.get("category") or []
    if "tips" in cats:
        return False
    return bool(r.get("steps")) or bool(r.get("ingredients"))


class SearchRecipesTool(Tool):
    name = "search_recipes"
    description = "按用料/口味/类目/时间条件检索菜谱，返回最相关的若干道菜。"

    async def run(self, query: str, filters: Filters | None = None,
                  top_k: int = 8, include_knowledge: bool = False,
                  vegetarian: bool = False,
                  channels: list[str] | None = None,
                  rerank_query: str | None = None,
                  graph_mode: str = "local",
                  extra_terms: list[str] | None = None,
                  fast: bool = False,
                  preference_terms: list[str] | None = None,
                  shuffle: bool = False) -> ToolResult:
        from ..retrieval.constraints import expand_query, soft_constraints
        from ..retrieval.pipeline import get_pipeline
        if isinstance(filters, dict):
            filters = Filters.model_validate(filters)
        soft = soft_constraints(query)
        search_query = soft.normalized_query or query
        search_query = expand_query(search_query, soft.prefer_tags)
        exclude_categories = list(soft.exclude_categories)
        # 用户要一道菜时，酱料/底料不是菜。除非问句点名了某款酱料菜，
        # 或明确在问酱料怎么做，否则不把 condiment 混进推荐结果。
        if "condiment" not in exclude_categories and not re.search(
                r"(酱|调料|底料|蘸料|辣椒油|红油)", query):
            condiment_names = {
                str(r.get("display_name") or r.get("name") or "")
                for r in _load_recipes().values()
                if "condiment" in (r.get("category") or [])
            }
            if not any(n and n in query for n in condiment_names):
                exclude_categories.append("condiment")
        pipe = get_pipeline()
        result = await pipe.retrieve(search_query, filters or Filters(), channels=channels,
                                     include_knowledge=include_knowledge,
                                     vegetarian=vegetarian,
                                     rerank_query=rerank_query or search_query,
                                     graph_mode=graph_mode,
                                     extra_terms=extra_terms,
                                     fast=fast,
                                     preference_terms=preference_terms,
                                     prefer_tags=list(soft.prefer_tags),
                                     prefer_categories=list(soft.prefer_categories),
                                     avoid_step_terms=list(soft.avoid_step_terms),
                                     exclude_categories=exclude_categories)
        recipes = _load_recipes()
        hits = list(result.hits)
        if shuffle:
            from ..retrieval.diversify import shuffle_pool
            hits = shuffle_pool(hits)
        data = []
        citations: list[Citation] = []
        for h in hits:
            r = recipes.get(h.dish_id)
            if not r:
                continue
            if not include_knowledge and not is_dish(r):
                continue
            data.append({"dish_id": r["dish_id"], "name": r["display_name"],
                         "category": r["category"], "score": round(h.score, 4),
                         "time_minutes": r.get("time_minutes"),
                         "difficulty": r.get("difficulty")})
            citations.append(Citation(dish_id=r["dish_id"], display_name=r["display_name"],
                                      source_path=r["source_path"]))
            if len(data) >= top_k:
                break
        trace = {
            "channels": list(result.channels) or list(result.channel_counts.keys()),
            "channel_counts": result.channel_counts,
            "latency_ms": result.latency_ms,
            "filtered_out": result.filtered_out,
            "structured_recall": len(result.recall_ids),
            "filters_relaxed": result.filters_relaxed,
            "reranked": [
                {
                    "dish_id": h["dish_id"],
                    "name": recipes.get(h["dish_id"], {}).get("display_name", ""),
                    "score": h["score"],
                    "channel": h["channel"],
                    "channels": h.get("channels") or [h["channel"]],
                }
                for h in result.evidence
            ],
            "degraded": result.degraded,
            "notes": getattr(result, "notes", []),
            "filters": filters.model_dump() if filters else {},
            "soft_constraints": soft.to_trace(),
            "preference_terms": list(preference_terms or []),
            "graph_mode": result.graph_mode,
            "graph_stats": result.graph_stats,
            "graph_evidence": result.graph_evidence,
            "pinned": result.pinned,
        }
        return ToolResult(ok=True, data=data, citations=citations, trace=trace,
                          retryable=False, suggest=None if data else "换个关键词试试")


class GetRecipeByIdTool(Tool):
    name = "get_recipe_by_id"
    description = "按 dish_id 取菜谱详情（用料/步骤/小贴士），dish_id 来自检索结果。"

    async def run(self, dish_id: str) -> ToolResult:
        recipes = _load_recipes()
        if dish_id not in recipes:
            return ToolResult(ok=False, error_type="E_NOT_FOUND",
                              message=f"未找到 dish_id={dish_id}", suggest="请先用 search_recipes 获取 dish_id")
        r = recipes[dish_id]
        citations = [Citation(dish_id=r["dish_id"], display_name=r["display_name"],
                              source_path=r["source_path"])]
        return ToolResult(ok=True, data=r, citations=citations)


class PoolRecipesTool(Tool):
    """类目池：不走语义匹配，直接从语料按类目取样。

    用于「想吃有肉的硬菜」这类抽象愿望——语料里没有"硬菜"这个词，向量检索必然弱，
    但库里 111 道荤菜随手挑三道都是可用的。排序用「用时短 + 难度适中」加权，
    再按 query 做一次确定性轮转，保证同一个问题每次拿到同一批、不同问题能换样。
    """
    name = "pool_recipes"
    description = "按类目（荤菜/素菜/汤/主食…）直接从语料池取样，用于抽象偏好问句。"

    async def run(self, categories: list[str], limit: int = 5,
                  exclude: list[str] | None = None,
                  vegetarian: bool = False,
                  max_time: int | None = None,
                  seed: str = "", shuffle: bool = False) -> ToolResult:
        recipes = _load_recipes()
        exclude = [e for e in (exclude or []) if e]
        pool: list[dict] = []
        for r in recipes.values():
            if not is_dish(r):
                continue
            cats = r.get("category") or []
            if categories and not (set(categories) & set(cats)):
                continue
            ing_text = " ".join(str(i.get("name", "")) + " " + str(i.get("raw", ""))
                                for i in r.get("ingredients") or [])
            step_text = " ".join(str(s.get("action", "")) for s in r.get("steps") or [])
            if exclude and any(e in ing_text for e in exclude):
                continue
            if vegetarian and _MEAT.search(ing_text + " " + step_text):
                continue
            if max_time and r.get("time_minutes") and r["time_minutes"] > max_time:
                continue
            pool.append(r)
        if not pool:
            return ToolResult(ok=False, error_type="E_EMPTY",
                              message="该条件下没有可用菜谱", retryable=False,
                              suggest="放宽类目或时间条件")

        def rank(r: dict) -> tuple:
            t = r.get("time_minutes") or 90
            d = r.get("difficulty") or 3
            # DECISION: 用 crc32 而不是内置 hash()——内置 hash 受 PYTHONHASHSEED 影响，
            # 进程重启后同一个问题会换成另一批菜，和「每次拿到同一批」的设计承诺相反。
            tie = (zlib.crc32(f"{r['dish_id']}{seed}".encode()) % 997) / 997
            return (t * 0.6 + d * 8, tie)

        pool.sort(key=rank)
        if shuffle:
            from ..retrieval.diversify import shuffle_pool
            picked = shuffle_pool(pool, window=limit * 4)[: limit * 2]
        else:
            picked = pool[: limit * 2]
        # 同一个菜系/主料不重复太多：按主料去重
        seen_main: set[str] = set()
        chosen: list[dict] = []
        for r in picked:
            ings = [i.get("name", "") for i in (r.get("ingredients") or [])]
            main = ings[0] if ings else ""
            if main and main in seen_main:
                continue
            if main:
                seen_main.add(main)
            chosen.append(r)
            if len(chosen) >= limit:
                break
        for r in pool:
            if len(chosen) >= limit:
                break
            if r not in chosen:
                chosen.append(r)

        data = [{"dish_id": r["dish_id"], "name": r["display_name"],
                 "category": r["category"], "time_minutes": r.get("time_minutes"),
                 "difficulty": r.get("difficulty"),
                 "key_ingredients": [i.get("name", "") for i in (r.get("ingredients") or [])][:5]}
                for r in chosen]
        citations = [Citation(dish_id=r["dish_id"], display_name=r["display_name"],
                              source_path=r["source_path"]) for r in chosen]
        return ToolResult(ok=True, data=data, citations=citations, retryable=False,
                          trace={"pool": True, "pool_size": len(pool),
                                 "categories": categories})
