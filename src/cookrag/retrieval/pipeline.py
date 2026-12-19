"""检索管道编排（规格书 9.2 / 16.2）：并行三路 → 融合 → 重排 → 兜底。"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field

from ..common.logging import get_logger
from ..common.models import Filters, Hit
from ..llm.embed import EmbeddingProvider, get_embedder
from ..settings import Settings, get_settings
from .channels import KeywordRetriever, VectorRetriever
from .constraints import derive_recipe_tags, knowledge_terms
from .fusion import rrf_merge
from .ingredient_family import canonicalize, has_ingredient, is_seasoning
from .rerank import Reranker, get_reranker, rerank

log = get_logger("pipeline")

_MEAT_RE = re.compile(
    r"(猪|牛|羊|鸡(?!蛋)|鸭|鹅|鱼|虾|蟹|贝|蛤|肉|排骨|培根|火腿|腊肠|香肠|内脏|肝|肚|鱿|墨鱼)")
_VEG_RE = re.compile(
    r"(菜|瓜|豆|菇|菌|笋|藕|茄|椒|萝卜|番茄|西红柿|土豆|山药|南瓜|玉米|西兰花|花菜"
    r"|芹菜|菠菜|生菜|白菜|木耳|海带|豆腐|葱|姜|蒜)")
_STAPLE_EGG_RE = re.compile(r"(面粉|淀粉|面包|米饭|面条|年糕|鸡蛋|蛋)")
_NOUN_THEN_HEMIAN = re.compile(r"(?<![汤水油肉菜面粉米豆])和面")


def _avoid_hit(text: str, term: str) -> bool:
    """排除词命中。中文没有词边界，「汤和面分离」会被「和面」误伤。"""
    if not term or not text:
        return False
    if term == "和面":
        return _NOUN_THEN_HEMIAN.search(text) is not None
    return term in text


@dataclass
class RetrievalResult:
    hits: list[Hit]
    channel_counts: dict[str, int] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    degraded: bool = False
    evidence: list[dict] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)
    filtered_out: int = 0
    filters_relaxed: bool = False
    notes: list[str] = field(default_factory=list)
    # 结构化全量召回的命中 ID：硬条件命中的菜不依赖语义通道，评测直接看这份
    recall_ids: list[str] = field(default_factory=list)
    # ---- 图通道（方案 5.5）：字段加在 RetrievalResult 上，不动 Hit 契约 ----
    graph_mode: str = "off"
    graph_evidence: list[dict] = field(default_factory=list)
    graph_stats: dict = field(default_factory=dict)
    pinned: list[str] = field(default_factory=list)


class RetrievalPipeline:
    def __init__(self, settings: Settings, embedder: EmbeddingProvider,
                 reranker: Reranker | None = None) -> None:
        self.s = settings
        self.cfg = settings.retrieval_cfg
        self.embedder = embedder
        self.reranker = reranker or get_reranker(settings)
        self.vec = VectorRetriever(settings, embedder)
        self.kw = KeywordRetriever(settings)
        self._text_cache: dict[str, str] | None = None
        self._meta_cache: dict[str, dict] | None = None
        # aclose() 之后置位：单例被外部（如 eval 脚本）关掉后，get_pipeline 要能重建
        self.closed = False

    async def retrieve(self, query: str, filters: Filters | None = None,
                       channels: list[str] | None = None,
                       include_knowledge: bool = False,
                       vegetarian: bool = False,
                       rerank_query: str | None = None,
                       graph_mode: str = "local",
                       extra_terms: list[str] | None = None,
                       fast: bool = False,
                       preference_terms: list[str] | None = None,
                       prefer_tags: list[str] | None = None,
                       prefer_categories: list[str] | None = None,
                       avoid_step_terms: list[str] | None = None,
                       exclude_categories: list[str] | None = None) -> RetrievalResult:
        f = filters or Filters()
        cfg_channels = self.cfg.get("channels", [])
        enabled = {c["name"]: c for c in cfg_channels if c.get("enabled", True)}
        # A/B 与线上排障开关：COLBERT_ENABLED=0 时整条晚交互通道摘掉（不动 yaml）
        if os.environ.get("COLBERT_ENABLED", "1").strip() in ("0", "false", "False"):
            enabled.pop("colbert", None)
        if channels:
            enabled = {k: v for k, v in enabled.items() if k in set(channels)}
        if not enabled:
            enabled = {c["name"]: c for c in cfg_channels if c.get("enabled", True)}

        async def _run(name: str, top_k: int, flt: Filters):
            t0 = time.perf_counter()

            async def call() -> list[Hit]:
                if name == "vector":
                    return await self.vec.search(query, flt, top_k)
                if name == "keyword":
                    return await self.kw.search(query, flt, top_k)
                return []  # graph 走 graph_store，不在这里

            try:
                hits = await asyncio.wait_for(call(), timeout=3.0)
            except TimeoutError:
                log.warning("channel_timeout_degraded", channel=name)
                hits = []
            return name, hits, (time.perf_counter() - t0) * 1000

        results = await asyncio.gather(*[
            _run(n, int(c["top_k"]), f) for n, c in enabled.items()
            if n not in ("colbert", "graph")
        ])
        channel_hits: dict[str, list[Hit]] = {}
        latency: dict[str, float] = {}
        counts: dict[str, int] = {}
        for name, hits, ms in results:
            channel_hits[name] = hits
            latency[name] = round(ms, 1)
            counts[name] = len(hits)

        weights = {n: float(c.get("weight", 1.0)) for n, c in enabled.items()
                   if n not in ("colbert", "graph")}
        k = int(self.cfg.get("fusion", {}).get("k", 60))
        merged = rrf_merge(channel_hits, weights, k)

        # ---- 结构化全量召回：硬条件命中的菜不交给语义通道碰运气 ----
        # 374 道菜全扫一遍是毫秒级；先算出来，既决定是否还值得跑图，也作为
        # 「牛肉/海鲜/一小时内」这类约束题的召回保底。
        notes: list[str] = []
        structured_hits = await asyncio.to_thread(
            self._metadata_recall, f, include_knowledge, vegetarian,
            prefer_tags, avoid_step_terms, exclude_categories)
        # 问句里出现完整菜名时，把这道菜保底放进候选与 pinned；
        # 否则「洋葱炒鸡蛋要放多少盐」会被别的炒蛋菜挤掉。
        exact_dish = self._exact_dish(query)
        if exact_dish and exact_dish not in {h.dish_id for h in structured_hits}:
            structured_hits.append(Hit(dish_id=exact_dish, channel="keyword",
                                       score=0.0, reason="精确菜名"))
        structured_ids = list(dict.fromkeys(h.dish_id for h in structured_hits))

        # 知识题词法召回：向量通道常把「生熟案板」判成菜谱操作，漏掉食品安全
        # 这类知识文档。按原文术语重叠补一轮确定性候选，再交给锚定。
        knowledge_hits = await asyncio.to_thread(
            self._knowledge_lexical, query, include_knowledge)
        knowledge_ids = {h.dish_id for h in knowledge_hits}

        # ---- 图通道（GraphRAG）：实体链接 → 局部/全局，产出候选并集 + 证据 ----
        # DECISION: 图不参与 RRF 打分（避免「图命中既进候选又抬分」的双重计权），
        # 而是走 pinned 保底：满足硬约束的菜必须出现在前 5。
        graph_cfg = self.cfg.get("graph", {})
        graph_evidence: list[dict] = []
        graph_stats: dict = {}
        pinned: list[str] = []
        if exact_dish:
            pinned.append(exact_dish)
        used_graph_mode = "off"
        graph_pool: list[Hit] = []
        # 食材题已经有足够结构化命中时，图只是在重复回答「哪些菜含牛肉」；
        # 跳过它能省掉一次 5s 超时风险和实体链接调用，排序仍由预排+重排负责。
        skip_graph = (bool(f.include_ingredients)
                      and len(structured_hits) >= int(graph_cfg.get("skip_if_structured", 12)))
        if skip_graph and graph_mode != "off":
            notes.append(f"结构化召回已命中 {len(structured_hits)} 道，图通道降级跳过")
        elif "graph" in enabled and graph_mode != "off" \
                and graph_cfg.get("enabled", True):
            # 图通道里有一次快速模型的实体链接调用（link_llm）。它跑在
            # search_recipes 工具内部，而工具外壳只有 12s 超时——上游模型一慢，
            # 整个检索就变成 E_TOOL_TIMEOUT 甩给用户。图只是加权项，宁可降级跳过。
            try:
                used_graph_mode, graph_evidence, graph_stats, pinned, graph_pool = \
                    await asyncio.wait_for(
                        self._graph_stage(query, f, graph_mode, extra_terms), timeout=5.0)
            except TimeoutError:
                log.warning("graph_stage_timeout_degraded", query=query[:40])
                used_graph_mode, graph_evidence, graph_stats, pinned, graph_pool = \
                    "off", [], {"notes": ["图通道超时，本轮降级跳过"]}, [], []
            if graph_stats.get("link_ms") is not None:
                latency["graph"] = round(
                    float(graph_stats.get("link_ms") or 0)
                    + float(graph_stats.get("local_ms") or 0)
                    + float(graph_stats.get("global_ms") or 0), 1)
            counts["graph"] = len(graph_pool)
            if graph_stats.get("notes"):
                notes.extend(graph_stats["notes"])
            # 图候选并入候选池（去重），排在有排名的命中之后
            seen = {(h.dish_id, h.chunk_id) for h in merged}
            for h in graph_pool:
                if (h.dish_id, h.chunk_id) not in seen:
                    merged.append(h)
                    seen.add((h.dish_id, h.chunk_id))
        if "colbert" in enabled:
            pre = int(enabled["colbert"].get("top_k", 300))
            t_cb = time.perf_counter()
            cb_hits = await asyncio.to_thread(
                self._colbert_rank, query, merged, pre, enabled["colbert"].get("weight", 1.1))
            latency["colbert"] = round((time.perf_counter() - t_cb) * 1000, 1)
            if cb_hits is None:
                counts["colbert"] = 0
                notes.append("colbert 索引缺失或不可用，本轮跳过词级晚交互")
            else:
                channel_hits["colbert"] = cb_hits
                counts["colbert"] = len(cb_hits)
                weights["colbert"] = float(enabled["colbert"].get("weight", 1.1))
                merged = rrf_merge(channel_hits, weights, k)  # 带上 colbert 重新融合
                # graph 不参与 RRF（见上方 DECISION），重新融合会把上面并进来的图候选冲掉；
                # 再补一次，否则图约束菜和 pinned 保底会静默失效。
                if graph_pool:
                    seen = {(h.dish_id, h.chunk_id) for h in merged}
                    for h in graph_pool:
                        if (h.dish_id, h.chunk_id) not in seen:
                            merged.append(h)
                            seen.add((h.dish_id, h.chunk_id))
                notes.append(f"colbert 在 {pre} 条粗筛候选上做 MaxSim，入融合 {len(cb_hits)} 条")

        # 结构化命中统一补在语义/图/colbert 之后：不参与 RRF 抬分，只保证
        # 硬条件命中的菜都在候选池里，排序交给 _cheap_rank。
        if structured_hits:
            seen_ids = {h.dish_id for h in merged}
            added = [h for h in structured_hits if h.dish_id not in seen_ids]
            if added:
                merged.extend(added)
            notes.append(f"结构化全量召回 {len(structured_ids)} 道（语义通道外补入 {len(added)}）")
        if knowledge_hits:
            seen_ids = {h.dish_id for h in merged}
            added = [h for h in knowledge_hits if h.dish_id not in seen_ids]
            if added:
                merged.extend(added)
            notes.append(f"知识词法召回 {len(knowledge_hits)} 条（补入 {len(added)}）")

        if exact_dish and exact_dish not in pinned:
            pinned.append(exact_dish)

        # ---- 结构化过滤后置：Milvus 集合里没有 category/time 字段，统一按语料元数据过滤 ----
        filtered, dropped = await asyncio.to_thread(
            self._post_filter, merged, f, include_knowledge, vegetarian,
            avoid_step_terms, exclude_categories)
        # 不在检索层自动放宽硬约束：时间/厨具/主食材/类目被丢掉后，答案会把
        # 150 分钟的肘子端给「30 分钟」的用户。没有满足条件的菜就返回空，
        # 由 judge/答案层如实说「凑不齐」；需要放宽时走显式的 relax_filters 并留 trace。
        relaxed = False

        # 取候选文本供重排。pinned（图约束解出来的菜）必须进重排池，
        # 否则它们排在 merged 尾部、被 [:15] 截掉，pinned 保底就成了空话。
        pool = filtered
        if pinned:
            pin_hits = [h for h in filtered if h.dish_id in set(pinned)][:6]
            pin_ids = {h.dish_id for h in pin_hits}
            pool = pin_hits + [h for h in filtered if h.dish_id not in pin_ids]
        # 两阶段：先用确定性信号排一个廉价序，再让 cross-encoder 只看前 N 条。
        # 食材族命中与「主料前 2 位」把真正的牛肉菜排到前面；图 pinned 继续保底。
        rerank_cfg = self.cfg.get("rerank", {})
        target_n = int(rerank_cfg.get("top_n", 8))
        cheap = self._cheap_rank(pool, f, pinned, preference_terms, prefer_tags,
                                 prefer_categories)
        cross_n = int(rerank_cfg.get("candidates", 6))
        if include_knowledge:
            cross_n = max(cross_n, 8)
        if fast:
            # 分解/配餐的槽位检索只要求「每个槽位有足够候选」，不需要再为
            # 4-6 个子查询各跑一次 CPU cross-encoder；确定性预排已按食材/类目排序。
            final = cheap[:target_n]
            degraded_rerank = True
            notes.append("快速模式：未跑 cross-encoder，按确定性预排返回")
        else:
            cross_pool = cheap[:cross_n]
            texts = await self._fetch_texts([h.dish_id for h in cross_pool])
            # DECISION: 交叉编码器打分是同步 CPU 重活（自述 3s/次），直接在协程里跑会卡死
            # 整个事件循环；与同文件 _post_filter/_fetch_texts 一致放进线程池。
            # reranker 是只读推理（CrossEncoder.predict 不改权重、无共享可变态），
            # 并发调用安全；代价是多请求时 CPU 争抢，属可接受的吞吐换延迟。
            # 重排是「排序优化」而不是「能不能用」：给固定预算，超时就按廉价序返回。
            rerank_budget = float(rerank_cfg.get("timeout_s", 5.0))
            try:
                final, degraded_rerank = await asyncio.wait_for(
                    asyncio.to_thread(
                        rerank,
                        rerank_query or query, cross_pool, texts, self.reranker,
                        enabled=bool(rerank_cfg.get("enabled", True)),
                        top_n=min(target_n, len(cross_pool)),
                        min_score=float(self.cfg.get("guard", {}).get("min_rerank_score", 0.25)),
                        mmr_lambda=float(self.cfg.get("mmr", {}).get("lambda", 0.7)),
                        candidate_mult=1,
                        text_chars=int(rerank_cfg.get("text_chars", 400)),
                    ),
                    timeout=rerank_budget,
                )
            except TimeoutError:
                log.warning("rerank_timeout_degraded", timeout_s=rerank_budget,
                            pool=len(cross_pool))
                final = cheap[:target_n]
                degraded_rerank = True
                notes.append(f"重排超过 {rerank_budget:.1f}s，按食材/主料预排顺序返回")
        # cross-encoder 只排了前 N 条；剩余名额按廉价序补齐，交给 judge 判定，
        # 不在检索层直接判死。
        if len(final) < target_n:
            chosen_ids = {h.dish_id for h in final}
            for h in cheap:
                if h.dish_id in chosen_ids:
                    continue
                final.append(h)
                if len(final) >= target_n:
                    break

        # ---- pinned 保底：满足硬约束的菜至少进前 5（方案 5.5）----
        pinned_min = int(self.cfg.get("graph", {}).get("pinned_min", 2))
        if pinned and final:
            want = [d for d in pinned if d in {h.dish_id for h in pool}][:max(pinned_min, 1)]
            have = {h.dish_id for h in final if h.dish_id in set(pinned)}
            for did in want:
                if len(have) >= pinned_min:
                    break
                if did in have:
                    continue
                hit = next((h for h in pool if h.dish_id == did), None)
                if hit is None:
                    continue
                if len(final) < 5:
                    final.append(hit)
                else:
                    # 只在前 5 名内替换非 pinned 候选。target_n 从 5 提到 8 后，
                    # 从末尾替换会把保底菜放到第 7-8 位，等于没有保底。
                    for idx in range(4, -1, -1):
                        if final[idx].dish_id not in set(pinned):
                            final[idx] = hit
                            break
                have.add(did)

        # 空结果不再自动放宽过滤重查：放宽路径会丢掉时间/厨具/主食材，
        # 把不满足条件的菜当成召回结果。保持空结果，交给上层如实回答。
        # 需要放宽时由 judge 的 relax_filters 动作显式执行，并在 trace 记 dropped。

        # 知识实体锚定（仅知识通道）：query 明确点了设备/技法名却被菜谱语义压过时保底
        if include_knowledge:
            final = self._anchor_knowledge(query, pool, final, pinned, knowledge_ids)

        # 每个菜被哪些通道召回到（解释「为什么推荐它」时要如实说全，不能只报一个通道；
        # Hit 契约没有 channels 字段，随 evidence 一起带给 tool/trace 层）
        dish_channels: dict[str, list[str]] = {}
        for ch_name, ch_hits in channel_hits.items():
            for h in ch_hits:
                bucket = dish_channels.setdefault(h.dish_id, [])
                if ch_name not in bucket:
                    bucket.append(ch_name)
        for h in graph_pool:
            bucket = dish_channels.setdefault(h.dish_id, [])
            if "graph" not in bucket:
                bucket.append("graph")

        return RetrievalResult(
            hits=final, channel_counts=counts, latency_ms=latency,
            degraded=degraded_rerank,
            evidence=[{"dish_id": h.dish_id, "score": round(h.score, 4),
                       "channel": h.channel,
                       "channels": dish_channels.get(h.dish_id, [h.channel])}
                      for h in final],
            channels=list(enabled.keys()), filtered_out=dropped, filters_relaxed=relaxed,
            notes=notes, graph_mode=used_graph_mode, recall_ids=structured_ids,
            graph_evidence=graph_evidence, graph_stats=graph_stats, pinned=pinned,
        )

    # ---- 图通道：链接 → 局部/全局 → 候选与证据 ----
    async def _graph_stage(self, query: str, f: Filters, graph_mode: str,
                           extra_terms: list[str] | None) -> tuple[str, list[dict], dict, list[str], list[Hit]]:
        from .graph_global import global_retrieve, has_overview_intent
        from .graph_link import link_timed
        from .graph_local import local_retrieve
        from .graph_store import get_graph_store
        gc = self.cfg.get("graph", {})
        notes: list[str] = []
        stats: dict = {}
        evidence: list[dict] = []
        pinned: list[str] = []
        pool: list[Hit] = []
        try:
            store = get_graph_store(self.s)
        except Exception as exc:  # noqa: BLE001
            return "off", [], {"notes": [f"图后端不可用: {str(exc)[:60]}"]}, [], []
        stats["backend"] = getattr(store, "backend", "memory")
        if stats["backend"] == "memory":
            notes.append("graph_backend=memory（Neo4j 不可用，已切内存后端）")
        terms = [*(f.include_ingredients or []), *(extra_terms or [])]
        try:
            linked, link_ms = await link_timed(query, self.s, store,
                                               extra_terms=f.include_ingredients or extra_terms)
        except Exception as exc:  # noqa: BLE001
            linked, link_ms = None, 0.0
            notes.append(f"实体链接失败: {str(exc)[:60]}")
        stats["link_ms"] = link_ms
        stats["link"] = linked.to_trace() if linked else {}
        overview = has_overview_intent(query)
        no_anchor = linked is None or (linked.empty and not terms)
        if no_anchor and not (overview and graph_mode in ("global", "hybrid")):
            # 既没实体也没有概览意图，图通道跑起来只会空转
            stats["notes"] = notes + ["没有可链接的实体、也不是概览问句，图通道本轮跳过"]
            return "off", [], stats, [], []

        if graph_mode in ("local", "hybrid") and not no_anchor:
            t0 = time.perf_counter()
            assert linked is not None  # no_anchor 已排除 None 分支
            try:
                lr = await asyncio.to_thread(
                    local_retrieve, store, f, linked, gc,
                    int(gc.get("local_top_k", 50)))
            except Exception as exc:  # noqa: BLE001
                lr = None
                notes.append(f"图局部检索失败: {str(exc)[:60]}")
            stats["local_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if lr is not None:
                evidence.extend(lr.evidence)
                pinned = list(lr.pinned)
                stats["local"] = {"candidates": len(lr.dish_scores),
                                  "triples": len(lr.evidence),
                                  "pinned": len(pinned)}
                local_w = float(gc.get("local_weight", 0.9))
                for did, score in list(lr.dish_scores.items())[:15]:
                    pool.append(Hit(dish_id=did, channel="graph", kind="triple",
                                    score=float(score) * local_w))

        if graph_mode in ("global", "hybrid"):
            t0 = time.perf_counter()
            try:
                gr = await asyncio.to_thread(global_retrieve, query, store, self.s,
                                             int(gc.get("global_top_k", 8)))
            except Exception as exc:  # noqa: BLE001
                gr = None
                notes.append(f"图全局检索失败: {str(exc)[:60]}")
            stats["global_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if gr is not None:
                stats["global"] = {"communities": len(gr.communities),
                                   "dishes": len(gr.dishes)}
                stats["communities"] = gr.communities[:3]
                notes.extend(gr.notes)
                global_w = float(gc.get("global_weight", 0.6))
                for did, score in gr.dishes:
                    pool.append(Hit(dish_id=did, channel="graph", kind="community",
                                    score=float(score) * global_w))
                for did, _score in gr.dishes[:3]:
                    if did not in pinned:
                        pinned.append(did)

        # 证据预算：按整条截断（不截半句），超出就丢尾部
        evidence = self._trim_evidence(evidence,
                                       int(gc.get("evidence_token_budget", 1200)) * 1.33)
        stats["evidence_chars"] = sum(len(e.get("evidence") or "") for e in evidence)
        stats["notes"] = notes
        return graph_mode, evidence, stats, pinned, pool

    @staticmethod
    def _trim_evidence(rows: list[dict], budget_chars: float) -> list[dict]:
        out: list[dict] = []
        used = 0.0
        for r in sorted(rows, key=lambda x: (-float(x.get("score") or 0), x.get("dish_id") or "")):
            n = len(r.get("evidence") or "") + 24
            if used + n > budget_chars:
                continue
            used += n
            out.append(r)
        return out

    # ---- ColBERT：在粗筛候选上做 token 级 MaxSim ----
    def _colbert_rank(self, query: str, merged: list[Hit], pre: int,
                      weight: float) -> list[Hit] | None:
        try:
            from .colbert import get_colbert
            ch = get_colbert(self.s, self.embedder)
            if ch is None or not ch.available:
                return None
            pool = [h for h in merged[:pre] if h.chunk_id]
            if not pool:
                return None
            by_id = {str(h.chunk_id): h for h in pool}
            ranked = ch.rank(query, list(by_id.keys()))
            if not ranked:
                return None
            out: list[Hit] = []
            for cid, score in ranked[: int(self.cfg.get("colbert", {}).get("top_k", 50))]:
                base = by_id[cid]
                out.append(Hit(dish_id=base.dish_id, chunk_id=cid,
                               channel="colbert", score=float(score)))
            return out
        except Exception as exc:  # noqa: BLE001
            log.warning("colbert_channel_failed", error=str(exc)[:160])
            return None

    # ---- 元数据过滤 ----
    def _meta(self) -> dict[str, dict]:
        if self._meta_cache is not None:
            return self._meta_cache
        out: dict[str, dict] = {}
        path = self.s.processed_dir / "recipes.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ings = r.get("ingredients") or []
                    cats = list(r.get("category") or [])
                    is_knowledge = "tips" in cats
                    out[r["dish_id"]] = {
                        "name": r.get("display_name") or r.get("name") or "",
                        "category": cats,
                        "cuisine": list(r.get("cuisine") or []),
                        "flavor": list(r.get("flavor") or []),
                        "time": r.get("time_minutes"),
                        "difficulty": r.get("difficulty"),
                        "ingredients": " ".join(
                            str(i.get("name", "")) + " " + str(i.get("raw", "")) for i in ings),
                        "steps": " ".join(str(s.get("action", "")) for s in r.get("steps") or []),
                        # 忌口要查步骤/贴士：用料表常漏掉「拍两瓣大蒜」这类操作级食材
                        "step_texts": [str(s.get("action", "")) for s in r.get("steps") or []],
                        "tip_texts": [str(t) for t in (r.get("tips") or [])],
                        # 知识文档（tips/learn、tips/advanced）没有用料步骤，
                        # 重排文本必须用概述+要点，否则 cross-encoder 看到空文本会把它压到菜谱后面
                        "intro": str(r.get("intro") or ""),
                        "knowledge": " ".join(str(t) for t in (r.get("tips") or [])),
                        "is_knowledge": is_knowledge,
                        "tools": list(r.get("tools") or []),
                        "ingredient_names": [str(i.get("name") or "") for i in ings],
                        "tags": derive_recipe_tags(r),
                        "is_dish": (not is_knowledge)
                        and bool(r.get("steps") or r.get("ingredients")),
                    }
        self._meta_cache = out
        return out

    def _post_filter(self, hits: list[Hit], f: Filters, include_knowledge: bool,
                     vegetarian: bool, avoid_step_terms: list[str] | None = None,
                     exclude_categories: list[str] | None = None) -> tuple[list[Hit], int]:
        meta = self._meta()
        meat_re = _MEAT_RE
        out: list[Hit] = []
        dropped = 0
        seen: set[str] = set()
        for h in hits:
            if h.dish_id in seen:
                continue
            m = meta.get(h.dish_id)
            if not m:
                dropped += 1
                continue
            if not include_knowledge and not m["is_dish"]:
                dropped += 1
                continue
            if vegetarian and meat_re.search(m["ingredients"] + " " + m["steps"]):
                dropped += 1
                continue
            if exclude_categories and (set(exclude_categories) & set(m["category"])):
                dropped += 1
                continue
            if avoid_step_terms:
                avoid_text = " ".join(
                    [m.get("intro") or ""] + list(m.get("step_texts") or [])
                    + list(m.get("tip_texts") or []))
                if any(_avoid_hit(avoid_text, term) for term in avoid_step_terms):
                    dropped += 1
                    continue
            if f.category and not (set(f.category) & set(m["category"])):
                dropped += 1
                continue
            # 「厨房只有烤箱」：此前 tools 只写进 Filters，检索层没执行，结果推荐了
            # 需要炒锅的菜。没有对应厨具的菜直接排除。
            if f.tools and not (set(f.tools) & set(m.get("tools") or [])):
                dropped += 1
                continue
            if f.max_time_minutes:
                # 未知时长不能算「满足」：20 分钟的约束里塞一道没标时长的菜最伤信任
                if m["time"] is None or m["time"] > f.max_time_minutes:
                    dropped += 1
                    continue
            if f.max_difficulty and m["difficulty"] and m["difficulty"] > f.max_difficulty:
                dropped += 1
                continue
            if f.exclude_ingredients:
                segments = (
                    [str(n) for n in (m.get("ingredient_names") or [])]
                    + list(m.get("step_texts") or [])
                    + list(m.get("tip_texts") or [])
                )
                if any(
                    ex and any(has_ingredient([seg], str(ex), include_seasoning=True)
                               for seg in segments if seg)
                    for ex in f.exclude_ingredients
                ):
                    dropped += 1
                    continue
            if f.include_ingredients and not any(
                    ing and (has_ingredient(
                        m["ingredient_names"], str(ing),
                        include_seasoning=is_seasoning(str(ing)))
                        # 少数半成品/复合菜谱的用料行没有独立名词（「2 人 1 顿 520g」），
                        # 但菜名末尾就是主食材：半成品意面、炒方便面。只认末尾，
                        # 避免「鱼香茄子」被「鱼」误判成含鱼。
                        or str(m.get("name") or "").endswith(str(ing)))
                    for ing in f.include_ingredients):
                dropped += 1
                continue
            seen.add(h.dish_id)
            out.append(h)
        return out, dropped

    def _exact_dish(self, query: str) -> str | None:
        """问句里出现完整菜名时返回该 dish_id；只认真菜，不认 tips 文档和工具词。"""
        q = query or ""
        best = ""
        exact = None
        for did, m in self._meta().items():
            name = str(m.get("name") or "")
            if m.get("is_dish") and len(name) >= 2 and name in q and len(name) > len(best):
                best = name
                exact = did
        if exact:
            return exact
        # 菜名被上下文拆开时：用户说「只有一个电饭煲，蒸米饭水放多少」，
        # 库里同时有「电饭煲蒸米饭」「煮锅蒸米饭」。只认名字前缀的厨具
        # 也在问句里出现的那一道，避免拿到另一个厨具的版本。
        best = ""
        for did, m in self._meta().items():
            name = str(m.get("name") or "")
            if not m.get("is_dish"):
                continue
            for tool in m.get("tools") or []:
                tool = str(tool or "")
                if not tool or tool not in q or not name.startswith(tool):
                    continue
                core = name[len(tool):]
                if len(core) >= 2 and core in q and len(name) > len(best):
                    best = name
                    exact = did
        if exact:
            return exact
        # 字面没命中时按别名归一后再比一次（番茄炒蛋 ≈ 西红柿炒鸡蛋）。
        cq = canonicalize(q)
        cbest = ""
        for did, m in self._meta().items():
            name = str(m.get("name") or "")
            cname = canonicalize(name)
            if m.get("is_dish") and len(cname) >= 2 and cname in cq and len(cname) > len(cbest):
                cbest = cname
                exact = did
        return exact

    def _knowledge_lexical(self, query: str, include_knowledge: bool) -> list[Hit]:
        """按知识文档原文的术语重叠补候选，避免只靠语义通道漏掉安全/原理文档。"""
        if not include_knowledge:
            return []
        terms = knowledge_terms(query)
        if not terms:
            return []
        out: list[Hit] = []
        for did, m in self._meta().items():
            if not m.get("is_knowledge"):
                continue
            text = " ".join([str(m.get("name") or ""), str(m.get("intro") or ""),
                             str(m.get("knowledge") or "")])
            name = str(m.get("name") or "")
            matched = [t for t in terms if t in text]
            title_hit = any(t in name for t in matched)
            if len(matched) >= 2 or title_hit:
                out.append(Hit(dish_id=did, channel="keyword",
                               score=1.0 if title_hit else 0.5,
                               reason="知识词法召回"))
        return out

    def _metadata_recall(self, f: Filters, include_knowledge: bool,
                         vegetarian: bool, prefer_tags: list[str] | None = None,
                         avoid_step_terms: list[str] | None = None,
                         exclude_categories: list[str] | None = None) -> list[Hit]:
        """硬条件全量召回：直接扫语料元数据，不依赖向量/BM25。

        只在有硬条件时启用；没有条件的泛推荐仍走语义召回，避免把 374 道菜
        全塞进候选池。命中范围与 _post_filter 完全一致，避免两套过滤器打架。
        """
        hard = bool(f.include_ingredients or f.category or f.max_time_minutes
                    or f.max_difficulty or f.tools)
        if not hard and not prefer_tags:
            return []
        meta = self._meta()
        hits = [
            Hit(dish_id=did, channel="keyword", score=0.0,
                reason="结构化全量召回")
            for did, m in meta.items()
            if include_knowledge or m["is_dish"]
        ]
        out, _ = self._post_filter(hits, f, include_knowledge, vegetarian,
                                    avoid_step_terms, exclude_categories)
        if prefer_tags:
            wanted = set(prefer_tags)
            out = [h for h in out if wanted & set(meta.get(h.dish_id, {}).get("tags") or ())]
        return out

    def _cheap_rank(self, hits: list[Hit], f: Filters,
                    pinned: list[str],
                    preference_terms: list[str] | None = None,
                    prefer_tags: list[str] | None = None,
                    prefer_categories: list[str] | None = None) -> list[Hit]:
        """确定性预排：融合分 + 食材命中 + 主料命中 + 画像偏好。"""
        meta = self._meta()
        terms = [str(t) for t in (f.include_ingredients or [])]
        prefs = [str(t).strip() for t in (preference_terms or []) if str(t).strip()]
        scored: list[tuple[float, int, Hit]] = []
        for idx, h in enumerate(hits):
            m = meta.get(h.dish_id) or {}
            names = list(m.get("ingredient_names") or [])
            # 图通道不参与 RRF（见 retrieve 内的 DECISION），它的 Hit.score 是图相关度，
            # 与 RRF 分不在同一量纲。直接相加会让图候选（约 1.0）压过所有语义命中
            # （约 0.03），知识题和明确菜名的 gold 连 cross-encoder 都进不去。
            # 图保底不在这里加分：pinned 在重排后单独插进前 5，避免几十条图候选
            # 同时被抬高、把语义排序整体挤掉。
            score = 0.0 if h.channel == "graph" else float(h.score or 0.0)
            if terms:
                matched_terms = [t for t in terms
                                 if has_ingredient(names, t, include_seasoning=is_seasoning(t))]
                if matched_terms:
                    score += 0.5
                    # 牛肉在用料前 2 位才算主料；火锅牛肉卷、肥牛配角靠后排。
                    # 调味料（五香粉等）本来就不可能占主料位，不做主料加成。
                    main_terms = [t for t in matched_terms if not is_seasoning(t)]
                    if any(has_ingredient(names[:2], t) for t in main_terms):
                        score += 0.3
                    # 多个食材时优先覆盖更全的菜（牛肉+土豆 > 只有土豆）
                    score += 0.2 * len(matched_terms) / len(terms)
            if prefer_tags:
                matched_tags = [t for t in prefer_tags if t in set(m.get("tags") or ())]
                if matched_tags:
                    score += min(0.75, 0.25 * len(matched_tags))
            if prefer_categories:
                # 带饭场景优先「菜」而不是饭/面成品；只是排序偏好，不做硬排除。
                if set(prefer_categories) & set(m.get("category") or ()):
                    score += 0.2
                # 前一晚备餐：45 分钟内能做完的优先，超过 1 小时的靠后。
                t = m.get("time")
                if isinstance(t, int) and t <= 45:
                    score += 0.1
                elif isinstance(t, int) and t > 60:
                    score -= 0.1
            if f.category:
                cats = set(m.get("category") or ())
                meat = _MEAT_RE.search(" ".join(names))
                if "vegetable_dish" in cats and not meat:
                    score += 0.1
                    vegs = [n for n in names if _VEG_RE.search(n) and not is_seasoning(n)]
                    if vegs:
                        score += 0.05
                    if not _STAPLE_EGG_RE.search(" ".join(names)):
                        score += 0.05
                elif "meat_dish" in cats and _MEAT_RE.search(" ".join(names[:1])):
                    score += 0.1
            if prefs:
                # 画像只做小幅加权：主食材/时间/厨具仍是硬约束，偏好不能把它们顶掉。
                hay = " ".join(str(m.get(k) or "") for k in
                               ("name", "intro", "ingredients", "steps", "knowledge",
                                "cuisine", "flavor"))
                matched = [t for t in prefs if t in hay]
                if matched:
                    score += min(0.45, 0.15 * len(matched))
            scored.append((score, -idx, h))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [h for _, _, h in scored]

    def _load_text_cache(self) -> dict[str, str]:
        if self._text_cache is not None:
            return self._text_cache
        out: dict[str, str] = {}
        path = self.s.processed_dir / "chunks.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        c = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    did = c.get("dish_id")
                    if did and did not in out:
                        out[did] = c.get("text", "")
        self._text_cache = out
        return out

    async def _fetch_texts(self, dish_ids: list[str]) -> dict[str, str]:
        if not dish_ids:
            return {}
        # DECISION: 重排文本优先用「菜名 + 用料 + 前两步」拼出来的结构化文本。
        # 单用 chunks.jsonl 首块（简介+难度+卡路里）时，交叉编码器看不到用料，
        # 「有肉的菜」这种问句打分几乎全平，重排等于没排。

        def _compose() -> dict[str, str]:
            meta = self._meta()
            cache = self._load_text_cache()
            out: dict[str, str] = {}
            for did in dish_ids:
                m = meta.get(did)
                if m:
                    if m.get("is_knowledge"):
                        # 知识文档：标题 + 概述 + 要点，让重排模型能判断「微波炉怎么用」这类问题
                        text = (f"{m['name']}；{m.get('intro', '')[:300]}；"
                                f"要点：{m.get('knowledge', '')[:600]}")
                    else:
                        # 控制长度：交叉编码器的耗时随 token 数线性上升，
                        # 菜名 + 前几个用料 + 前一步做法就足够判断相关性（20 条候选从 20s 降到 3s）
                        text = (f"{m['name']}；用料：{m['ingredients'][:40]}；"
                                f"做法：{(m['steps'] or '')[:60]}")
                    out[did] = text
                elif did in cache:
                    out[did] = cache[did][:120]
            return out

        return await asyncio.to_thread(_compose)

    # 知识文档标题里的通用前后缀，去掉后得到可与 query 做子串匹配的核心实体
    _KNOW_NAME_PREFIX = ("学习", "高级", "入门", "教程", "详解", "基础")
    _KNOW_NAME_SUFFIX = ("技巧", "大全", "指南", "教程", "方法", "攻略", "入门")

    def _knowledge_core_name(self, name: str) -> str:
        n = (name or "").strip()
        changed = True
        while changed and len(n) > 2:
            changed = False
            for p in self._KNOW_NAME_PREFIX:
                if n.startswith(p) and len(n) - len(p) >= 2:
                    n = n[len(p):]
                    changed = True
                    break
            if changed:
                continue
            for s in self._KNOW_NAME_SUFFIX:
                if n.endswith(s) and len(n) - len(s) >= 2:
                    n = n[:-len(s)]
                    changed = True
                    break
        return n

    def _anchor_knowledge(self, query: str, pool: list[Hit],
                          final: list[Hit], pinned: list[str],
                          lexical_ids: set[str] | None = None) -> list[Hit]:
        """知识实体锚定：query 明确出现「微波炉/焯水/油温」等设备或技法名时，
        即使 cross-encoder 把语义分给了菜谱（如「加热」→蒸/煮），也把对应知识文档
        保底进前 5。只在知识通道开启时调用；最多补 1 条，且不替换图硬约束 pinned 菜。
        """
        if not query:
            return final
        meta = self._meta()
        hit_hits: list[Hit] = []
        for h in pool:
            m = meta.get(h.dish_id)
            if not m or not m.get("is_knowledge"):
                continue
            core = self._knowledge_core_name(m.get("name") or "")
            if (len(core) >= 2 and core in query) \
                    or (lexical_ids and h.dish_id in lexical_ids):
                hit_hits.append(h)
        if not hit_hits:
            return final

        pinned_set = set(pinned or [])
        # 标题命中优先于「正文里偶然出现术语」的文档；词法召回优先于语义候选。
        # 注意标题命中可能是词法召回后合并进语义 pool 的 Hit，score 已被 RRF 覆盖，
        # 不能只看 Hit.score 排序。
        terms = set(knowledge_terms(query))

        def _priority(h: Hit) -> tuple[int, int, float]:
            name = str((meta.get(h.dish_id) or {}).get("name") or "")
            title_hit = any(t in name for t in terms)
            lex_hit = bool(lexical_ids and h.dish_id in lexical_ids)
            return (0 if title_hit else 1, 0 if lex_hit else 1, -float(h.score or 0))

        hit_hits.sort(key=_priority)
        for h in hit_hits:
            # 已在 final 但排在第 5 之后：也要前移。cross-encoder 常把知识文档
            # 压到菜谱后面（「微波炉」的概述不如菜谱步骤像答案），只补缺会漏掉它。
            if h.dish_id in {x.dish_id for x in final}:
                pos = next(i for i, x in enumerate(final) if x.dish_id == h.dish_id)
                # 知识题里标题精确命中的文档应该排到前面；它可能已在第 3-4 位，
                # 但前面仍是语义碰巧相似的菜谱，不能因为「已在前 5」就不动。
                if pos <= 1:
                    break
            else:
                if len(final) >= 5:
                    target = next((i for i in range(4, -1, -1)
                                   if final[i].dish_id not in pinned_set), None)
                    if target is None:
                        break
                    final[target] = h
                    pos = target
                else:
                    final.append(h)
                    pos = len(final) - 1
            # 标题精确命中的知识文档放到第 1 位；正文偶然命中的放到第 2 位，
            # 第 1 位留给 rerank 最高分的菜谱。否则「如何洗碗」这类泛知识会压过
            # 用户明确点名的「微波炉」。
            target_idx = 0 if _priority(h)[0] == 0 else 1
            if pos > target_idx:
                final.insert(target_idx, final.pop(pos))
            break  # 最多补 1 条，避免知识文档挤掉过多菜谱

        return final

    async def aclose(self) -> None:
        """按创建顺序的逆序关掉 channel（kw 后建先关），幂等，可被重复调用。"""
        if self.closed:
            return
        self.closed = True
        try:
            await self.kw.close()
        finally:
            self.vec.close()


# ---- 进程内单例：MilvusClient / AsyncElasticsearch 都是有状态连接，工具层每次检索
# 都 new 一个 pipeline 就会漏一整套连接（见 tools/recipe.py、tools/substitute.py）。----
_pipeline: RetrievalPipeline | None = None
_pipeline_settings: Settings | None = None
# get_pipeline 是同步函数（启动预热还会在 asyncio.to_thread 里调它），
# DECISION: 所以用 threading.Lock 而不是 asyncio.Lock——asyncio 锁不能跨线程用。
_pipeline_lock = threading.Lock()


def get_pipeline(settings: Settings | None = None) -> RetrievalPipeline:
    global _pipeline, _pipeline_settings
    s = settings or get_settings()
    with _pipeline_lock:
        # DECISION: get_settings() 带 @lru_cache，默认返回同一实例，但 get_pipeline
        # 也接受外部传入的 Settings，所以按值比较而不是 is：配置相同就复用连接池。
        if _pipeline is not None and not _pipeline.closed and _pipeline_settings == s:
            return _pipeline
        if _pipeline is not None and not _pipeline.closed:
            # 进程内改配置（换 Milvus/ES 地址）才会走到这：老管道的 aclose 是 async，
            # 同步上下文里关不掉，先丢引用；正常路径都由 shutdown 的 close_pipeline 收尾。
            log.warning("pipeline_settings_changed_rebuild")
        pipe = RetrievalPipeline(s, get_embedder(s))
        _pipeline, _pipeline_settings = pipe, s
        return pipe


async def close_pipeline() -> None:
    """关闭并释放单例管道（FastAPI shutdown 钩子调用）。"""
    global _pipeline, _pipeline_settings
    with _pipeline_lock:
        pipe, _pipeline, _pipeline_settings = _pipeline, None, None
    if pipe is None:
        return
    try:
        await pipe.aclose()
    except Exception:  # noqa: BLE001
        log.exception("pipeline_close_failed")
