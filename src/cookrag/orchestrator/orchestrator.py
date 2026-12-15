"""编排器主流程（P3 Agentic）：意图 → 记忆 → 路由 → 检索 → LLM 准入 → 纠正 → 作答 → 后校验。

链路（emit_trace=True 时逐段下发）：
memory → profile → intent(ft/复核/重试) → clarify? → route(通道) → hyde? → retrieve → rerank
→ critic_retrieval（硬信号，留档）→ judge（准入判定 + 归因）→（纠正：换通道/放宽/改写/分解）
→（仍不可用则联网，并标注来源）→ answer → answer_check → critic_answer

预算护栏：检索侧纠正最多 2 轮、换通道最多 1 次、改写最多 1 次；超预算直接联网或坦白。
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from ..agentic.clarify import check as clarify_check
from ..agentic.critic_answer import answer_relevance as answer_relevance_check
from ..agentic.critic_answer import evaluate as critic_answer_evaluate
from ..agentic.critic_retrieval import RetrievalVerdict
from ..agentic.critic_retrieval import evaluate as critic_retrieval_evaluate
from ..agentic.decompose import decompose, should_decompose
from ..agentic.explain import explain as explain_decision
from ..agentic.explain import explain_top_dish
from ..agentic.explain import is_explain_request
from ..agentic.hyde import expand as hyde_expand
from ..agentic.judge import JudgeVerdict, judge
from ..agentic.rewrite import rewrite as rewrite_query
from ..agentic.rewrite import should_rewrite
from ..agentic.router import ChannelPlan, complexity, fallback_plan, plan_channels
from ..common.errors import CookRagError
from ..common.logging import get_logger, new_trace_id, set_trace_id
from ..common.models import Filters, Hit, IntentResult, IntentType, ToolResult
from ..intent.classifier import IntentRouter
from ..intent.lexicon import infer_categories
from ..memory.context import resolve_anaphora, rolling_summary, session_history
from ..memory.decision import last_snapshot, save_snapshot
from ..memory.profile import get_profile_store, hard_exclusions, profile_prompt
from ..settings import get_settings
from ..tools.recipe import _load_recipes
from ..tools.registry import get_registry, make_filters
from .answer import clarify_answer, compose, give_up_answer
from .render import render_answer

log = get_logger("orchestrator")

_RETRYABLE = (IntentType.RECIPE_RECOMMEND, IntentType.KNOWLEDGE_QUERY, IntentType.RECIPE_DETAIL)
# 原理型问句：出现这些词说明用户在问「为什么」，本地菜谱只有做法、给不了道理
_WHY = re.compile(r"为什么|为啥|原理|原因|道理|科学|依据|是什么作用")
# 追问里出现这些词，说明用户是在问上一道菜的具体细节（盐量/火候/步骤/替代）
_FOLLOWUP = re.compile(r"(盐|糖|油|火候|时间|多久|几分钟|步骤|用料|多少|怎么|能不能|可以|替代|代替|换成|不放|要不要)")


def _follow_up_dish(query: str, history: list[dict]) -> str | None:
    """「那它要多少盐」这类追问直接锁定上一道菜，避免再去全库瞎检索。"""
    if not _FOLLOWUP.search(query):
        return None
    from ..memory.conversation import last_dish
    return last_dish(history)


# 联网检索前把「我不吃香菜」这类个人偏好从句子里剥掉，别拿它当搜索词；
# 带脱敏占位符的句子（手机/邮箱/身份证）整句丢掉，不让它污染搜索词。
_PREF_CLAUSE = re.compile(r"(我不吃|我不喜欢|我过敏|不吃|不要|别放|忌口|忌)")
_PII_CLAUSE = re.compile(r"\[(手机号|邮箱|身份证)\]|(地址|住址|家住)")


def web_safe_query(query: str) -> str:
    parts = [p.strip() for p in re.split(r"[，,。;；]", query) if p.strip()]
    keep = [p for p in parts if not _PREF_CLAUSE.search(p) and not _PII_CLAUSE.search(p)]
    return "，".join(keep) if keep else query


def _first_mentioned(text: str, cands: list[dict]) -> str | None:
    """答案正文里最先「正面提到」的候选菜名——用户眼里的「你推荐的那道」。

    要跳过否定语境：「香辣鸡爪煲偏辣，这次不推了」这句里也出现了菜名，
    但它恰恰是被否掉的那道；只看最先出现会把否掉的菜当成推荐结果。
    """
    neg = ("不推", "不建议", "不推荐", "别做", "偏辣", "太油", "算了", "换掉", "不适合")
    best: tuple[int, str] | None = None
    for c in cands:
        name = str(c.get("name") or "")
        if len(name) < 2:
            continue
        start = 0
        while True:
            pos = (text or "").find(name, start)
            if pos < 0:
                break
            window = (text or "")[max(0, pos - 12):pos]
            if not any(w in window for w in neg):
                if best is None or pos < best[0]:
                    best = (pos, name)
                break
            start = pos + len(name)
    return best[1] if best else None


_VEG = re.compile(r"(素菜|吃素|纯素|素的|全素|蔬菜为主)")
# 只有句子里出现明确的偏好信号才值得花一次 LLM 抽取，否则纯属浪费并制造噪声
_PREF_SIGNAL = re.compile(r"(喜欢|爱吃|不吃|不要|忌|过敏|少放|多放|清淡|重口|减脂|低盐|低糖|"
                          r"素食|素菜|每次|以后|受不了|讨厌)")


def _is_veg(query: str, exclusions: list[str] | None = None) -> bool:
    if _VEG.search(query):
        return True
    return any("素" in e for e in (exclusions or []))


def _resolve_dish_ids(name: str | None) -> list[dict]:
    """按展示名精确匹配 dish_id；同名多版本全部返回（规格 3.3 陷阱）。"""
    if not name:
        return []
    recipes = _load_recipes()
    return [r for r in recipes.values()
            if r["display_name"] == name or r["name"] == name][:6]


async def run_chat(query: str, session_id: str | None = None,
                   emit_trace: bool = False, user_id: str | None = None,
                   pre_intent: IntentResult | None = None,
                   pre_trace: list[dict] | None = None) -> AsyncIterator[dict]:
    trace_id = new_trace_id()
    set_trace_id(trace_id)
    orch = Orchestrator()
    async for ev in orch.run(query, session_id, emit_trace=emit_trace, user_id=user_id,
                             pre_intent=pre_intent, pre_trace=pre_trace):
        ev.setdefault("trace_id", trace_id)
        yield ev


class Orchestrator:
    def __init__(self) -> None:
        self.router = IntentRouter()
        self.tools = get_registry()
        self._offline = get_settings().offline_mode

    def _trace(self, span: str, **data: Any) -> dict:
        return {"event": "trace", "data": {"span": span, **data}}

    def _rerank_method(self) -> str:
        try:
            return Path(get_settings().rerank_model_path).name
        except Exception:  # noqa: BLE001
            return "rerank"

    # ---------- 候选整理 ----------
    def _dish_absent(self, intent: IntentResult, results: list) -> bool:
        """用户点名要的菜在候选里完全对不上 → 库里没有这道菜。"""
        name = (intent.entities.dish_name or "").strip()
        if not name or intent.type not in _RETRYABLE:
            return False
        from ..agentic.judge import dish_absent, corpus_names
        cands = self._candidates(results)
        names = corpus_names() or {c.get("name") or "" for c in cands}
        return dish_absent(name, list(names))

    def _candidates(self, results: list) -> list[dict]:
        recipes = _load_recipes()
        out: list[dict] = []

        def _rows(r: ToolResult) -> list[dict]:
            # get_recipe_by_id 返回的是单个 dict，search/pool 返回的是 list，两种都要认
            if isinstance(r.data, list):
                return [d for d in r.data if isinstance(d, dict)]
            if isinstance(r.data, dict):
                return [r.data]
            return []

        for r in results:
            if not isinstance(r, ToolResult):
                continue
            for d in _rows(r):
                if not d.get("dish_id"):
                    continue
                rec = recipes.get(d["dish_id"])
                if not rec:
                    continue
                out.append({
                    "id": d["dish_id"],
                    "name": rec.get("display_name"),
                    "category": rec.get("category"),
                    "time": rec.get("time_minutes"),
                    "difficulty": rec.get("difficulty"),
                    "ingredients": [i.get("name") for i in (rec.get("ingredients") or [])][:5],
                    "steps": [s.get("action") for s in (rec.get("steps") or [])][:2],
                })
        # 同一个菜可能同时来自 search 与详情，去重保序
        seen: set[str] = set()
        uniq = [c for c in out if not (c["id"] in seen or seen.add(c["id"]))]
        return uniq[:8]

    def _keep(self, results: list, citations: list, ids: set[str]) -> tuple[list, list]:
        kept_results = []
        for r in results:
            if not isinstance(r, ToolResult):
                continue
            if isinstance(r.data, list) and r.data and isinstance(r.data[0], dict) \
                    and "dish_id" in r.data[0]:
                rows = [d for d in r.data if d.get("dish_id") in ids]
                if not rows:
                    continue
                kept_results.append(r.model_copy(update={
                    "data": rows,
                    "citations": [c for c in r.citations if c.dish_id in ids]}))
            elif r.citations:
                kept_results.append(r)
        return kept_results, [c for c in citations if c.dish_id in ids or c.source == "web"]

    async def run(self, query: str, session_id: str | None = None,
                  emit_trace: bool = False, user_id: str | None = None,
                  pre_intent: IntentResult | None = None,
                  pre_trace: list[dict] | None = None) -> AsyncIterator[dict]:
        out: list[dict] | None = [] if emit_trace else None
        t_run = time.perf_counter()
        try:
            s = get_settings()
            uid = user_id or s.user_default_id

            # ---- 短期记忆：读历史 + 滚动摘要 + 指代补全 ----
            history = await session_history(session_id, query)
            summary = await rolling_summary(session_id, history)
            resolved, changed = resolve_anaphora(query, history)
            if out is not None:
                out.append(self._trace("memory", turns=len(history),
                                       summarized=bool(summary),
                                       resolved_query=resolved if changed else None))

            # ---- 自解释（P0）：问「为什么先推荐这道」，只读上一轮决策快照，不重新检索 ----
            snap = await last_snapshot(session_id)
            if is_explain_request(query, snap):
                text, ok = explain_decision(query, snap)
                if out is not None:
                    out.append(self._trace("explain", hit=ok,
                                           candidates=len((snap or {}).get("candidates") or []),
                                           has_snapshot=bool(snap)))
                    for ev in out:
                        yield ev
                if not ok:
                    names = [str(c.get("name")) for c in (snap or {}).get("candidates") or []
                             if c.get("name")][:4]
                    if names:
                        yield {"event": "clarify", "data": {
                            "question": "你说的是哪一道？",
                            "options": [{"label": n, "value": f"为什么先推荐{n}"}
                                        for n in names]}}
                yield {"event": "delta", "data": {"text": text}}
                yield {"event": "done", "data": {"degraded": False, "explain": True,
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            # ---- 长期画像 ----
            profile_items = await get_profile_store().list_items(uid)
            try:
                await get_profile_store().decay(uid)
            except Exception:  # noqa: BLE001
                pass
            if out is not None:
                out.append(self._trace("profile", user_id=uid, items=len(profile_items),
                                       exclusions=hard_exclusions(profile_items)))

            # ---- 意图：FastText + LLM 复核（≤3 次）----
            yield {"event": "intent", "data": {"phase": "classifying"}}
            if pre_intent is not None:
                # 多模态入口：意图由图片识别结果合成，不再走文本分类器（方案 6.6）
                intent = pre_intent
                if out is not None:
                    for item in (pre_trace or []):
                        out.append(self._trace(str(item.get("span") or "vision"),
                                               **(item.get("data") or {})))
            else:
                intent = await self.router.route(resolved)
            if out is not None:
                # IntentRouter 产的是 {"span":..., "data":{...}}，必须包成标准 trace 事件再下发
                for item in self.router.last_trace:
                    out.append(self._trace(str(item.get("span") or "intent"),
                                           **(item.get("data") or {})))
            if changed:
                dish = _follow_up_dish(query, history)
                if dish and intent.type in (IntentType.RECIPE_RECOMMEND, IntentType.KNOWLEDGE_QUERY,
                                            IntentType.PREFERENCE_UPDATE):
                    intent.type = IntentType.RECIPE_DETAIL
                    intent.entities.dish_name = dish
                elif dish and intent.type == IntentType.RECIPE_DETAIL and not intent.entities.dish_name:
                    intent.entities.dish_name = dish
            yield {"event": "intent", "data": {
                "type": intent.type.value,
                "confidence": round(intent.confidence, 3),
                "entities": intent.entities.model_dump(),
                "resolved_query": resolved if changed else None,
                "source": intent.source,
                "attempts": intent.attempts,
                "unclear": intent.unclear}}

            if intent.unclear:
                if out is not None:
                    for ev in out:
                        yield ev
                q = intent.clarify_question or "我没太懂你的意思，你是想问哪一类？"
                yield {"event": "clarify", "data": {
                    "question": q,
                    "options": [o.model_dump() for o in intent.clarify_options]}}
                yield {"event": "delta", "data": {"text": clarify_answer(q)}}
                yield {"event": "done", "data": {"degraded": False, "clarify": True,
                                                 "unclear": True,
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            if intent.type in (IntentType.CHITCHAT, IntentType.OUT_OF_SCOPE):
                text = render_answer(intent, [], query)
                yield {"event": "delta", "data": {"text": text}}
                yield {"event": "done", "data": {"degraded": self._offline}}
                return

            # ---- 长期画像注入检索过滤 ----
            merged = list(intent.entities.exclusions)
            for e in hard_exclusions(profile_items):
                if e not in merged:
                    merged.append(e)
            intent.entities.exclusions = merged

            # ---- P1 引导式追问：完全没条件时先问方向 ----
            need, question, options = clarify_check(
                query, intent.type.value, bool(intent.entities.dish_name), profile_items)
            if need and question:
                intent.need_clarify = True
                intent.clarify_question = question
                intent.clarify_options = options
                if out is not None:
                    out.append(self._trace("clarify", triggered=True,
                                           question=question, options=[o.label for o in options]))
                    for ev in out:
                        yield ev
                yield {"event": "clarify",
                       "data": {"question": question,
                                "options": [o.model_dump() for o in options]}}
                yield {"event": "delta", "data": {"text": clarify_answer(question)}}
                yield {"event": "done", "data": {"degraded": False, "clarify": True}}
                return

            # ---- 路由：类别推断 + 通道计划 + HyDE ----
            categories = infer_categories(query) or infer_categories(resolved)
            filters = make_filters(intent.entities, categories)
            ent = intent.entities
            n_constraints = sum(1 for v in (
                bool(ent.ingredients), bool(ent.exclusions), ent.servings is not None,
                ent.time_limit is not None, bool(ent.flavor)) if v)
            c_score, c_why = complexity(resolved, conf=intent.confidence,
                                        constraints=n_constraints)
            plan = plan_channels(intent.type.value,
                                 uncertain=bool(intent.confidence < 0.55 or intent.unclear),
                                 has_dish=bool(ent.dish_name),
                                 has_ingredients=bool(filters.include_ingredients),
                                 has_entities=bool(filters.include_ingredients or filters.tools),
                                 complexity_score=c_score, query=resolved)
            if out is not None:
                out.extend(self._prelude_traces(resolved, intent, plan, categories))
                out.append(self._trace("route_detail", complexity=c_score,
                                       why=c_why or ["常规问题"], channels=plan.channels))

            retrieval_query = resolved
            if (intent.type == IntentType.RECIPE_RECOMMEND and not intent.entities.dish_name
                    and not filters.include_ingredients and not self._offline):
                hypo = await hyde_expand(query, categories=categories, offline=self._offline)
                if hypo:
                    retrieval_query = hypo
                    if out is not None:
                        out.append(self._trace("hyde", hypothetical=hypo[:80], used=True))

            # ---- 检索 / 工具调度 ----
            results, citations, verdict = await self._dispatch(
                intent, retrieval_query, out, uid, filters=filters, plan=plan,
                rerank_query=resolved)

            # ---- 准入 judge + 纠正闭环 ----
            source = "kb"
            give_up = False
            citations = list(citations)
            judge_v = JudgeVerdict("relevant", "judge_uncertain",
                                   [d["id"] for d in self._candidates(results)], "accept", 0.6,
                                   "non-retrieval intent", "rule")
            exact_hit = bool(verdict and verdict.reasons and
                             ("exact_dish_match" in verdict.reasons
                              or "exact_dish_match" in [str(x) for x in verdict.reasons]))
            # DECISION: 用户点名要一道具体菜，但候选里没有任何一道对得上（例如「韩式炸鸡」
            # 「惠灵顿牛排」这类库外名菜），不能拿同类菜冒充。这条判定是确定性的，所以放在
            # judge 之前——省掉一次大模型调用，也避免 LLM 看到「都是牛肉菜」就放行。
            absent = self._dish_absent(intent, results)
            if absent and out is not None:
                out.append(self._trace("dish_absent", dish=intent.entities.dish_name or "",
                                       candidates=len(self._candidates(results))))
            if intent.type in _RETRYABLE and not self._offline and not exact_hit and not absent:
                results, citations, judge_v = await self._judge_loop(
                    intent, results, citations, out, filters, plan, intent.entities.exclusions)
            elif intent.type in _RETRYABLE and not absent:
                ids = [c["id"] for c in self._candidates(results)]
                if ids:
                    results, citations = self._keep(results, citations, set(ids))

            if absent:
                judge_v = JudgeVerdict("irrelevant", "corpus_mismatch", [], "web", 0.4,
                                       f"库里没有「{intent.entities.dish_name}」", "rule")

            usable = judge_v.usable or (not judge_v.usable_ids and judge_v.verdict != "irrelevant")
            need_web = (not usable) or judge_v.action == "web"
            # DECISION: 原理型问题（「为什么/原理/原因」）只要 judge 没判到 relevant，就说明本地只是
            # 「凑巧用到同样的东西」——问天妇罗面糊为什么用冰水，库里只有炸洋葱花也用了冰水，
            # 讲不了道理。这种先联网；网不通再退回来用本地部分结果，不至于空手。
            # 只看 verdict 不看 cause，是因为 judge 的 cause 标签在 corpus_mismatch / gold_missing
            # 之间抖，verdict 的 relevant/partial 相对稳定。
            if (intent.type == IntentType.KNOWLEDGE_QUERY
                    and judge_v.verdict != "relevant"
                    and _WHY.search(query)
                    and results):
                need_web = True

            # judge 判定为混合意图、需要用户先选一个时，直接引导追问，
            # 不再硬答（此前 relevant+clarify 会被强制改成 accept，导致答非所问）。
            if judge_v.action == "clarify" and judge_v.clarify_question:
                q = judge_v.clarify_question
                if out is not None:
                    out.append(self._trace("clarify", triggered=True, source="judge", question=q))
                    for ev in out:
                        yield ev
                    out = []
                yield {"event": "clarify", "data": {"question": q, "options": []}}
                yield {"event": "delta", "data": {"text": clarify_answer(q)}}
                yield {"event": "done", "data": {"degraded": False, "clarify": True}}
                return

            if intent.type in _RETRYABLE and (need_web or not results):
                if out:
                    for ev in out:
                        yield ev
                    out = []
                if get_settings().web_search_enabled and not self._offline:
                    yield {"event": "source",
                           "data": {"source": "web", "phase": "searching",
                                    "note": "本地菜谱库没有可靠结果，正在联网检索…"}}
                    web = await self._call("web_search", out, query=web_safe_query(query))
                    if out is not None and web.trace:
                        web_err = {} if web.ok else {
                            "error": web.error_type or "empty",
                            "error_message": (web.message or "")[:80],
                        }
                        out.append(self._trace("web_search", **{
                            **web.trace,
                            "adopted": bool(web.ok and web.data),
                            "query_filtered": web_safe_query(query) != query,
                            **web_err,
                            "reason": f"judge:{judge_v.cause}/{judge_v.action}",
                        }))
                    if out:
                        for ev in out:
                            yield ev
                        out = []
                    if web.ok and web.data:
                        source = "web"
                        results, citations = [web], list(web.citations)
                        yield {"event": "source",
                               "data": {"source": "web", "phase": "done", "count": len(web.data),
                                        "note": "本地菜谱库没有可靠结果，已改从网络检索"}}
                    elif results and judge_v.verdict != "irrelevant":
                        if out is not None:
                            out.append(self._trace("web_fallback", to="kb",
                                                   error=web.error_type or "empty"))
                    else:
                        give_up = True
                elif results and judge_v.verdict != "irrelevant":
                    source = "kb"
                else:
                    give_up = True

            if out:
                for ev in out:
                    yield ev
                out = []

            # ---- 决策快照：把「候选 / 位次 / 通道 / 重排分 / judge 结论」留下来，
            # 下一轮问「为什么先推荐它」时只读这份，不重新检索，保证说法一致。
            # 注意「推荐了哪一道」要等答案生成完才知道（模型可能选列表里第二道），
            # 所以真正落盘放在答案之后。 ----
            snapshot = self._build_snapshot(intent, results, judge_v, source, plan,
                                            intent.entities.exclusions)

            # ---- 答案生成 + 偏好抽取（并发）----
            profile_text = profile_prompt(profile_items)
            history_text = _history_text(history)
            extract_task = None
            if (get_settings().profile_auto_extract and not self._offline
                    and _PREF_SIGNAL.search(query)):
                extract_task = asyncio.create_task(_extract_and_store(uid, query, session_id))
            if give_up:
                text = give_up_answer(query)
                mode = "give_up"
                citations = []
            else:
                g_evidence, g_communities = self._graph_payload(results)
                text, mode = await compose(
                    query=query, intent=intent, results=results, citations=citations,
                    history_text=history_text, summary=summary, profile_text=profile_text,
                    web=(source == "web"),
                    graph_evidence=g_evidence, communities=g_communities,
                )
                # ---- 答案后校验：格式/引用/忌口/联网标注，不合格重写一次 ----
                checks = self._answer_checks(text, source, intent, query)
                failed = [c for c in checks if not c["passed"]]
                # 知识类 LLM 答案：确定性规则没抓到时，再用 fast 模型确认是否真的回应了问题。
                # 仅 LLM 模式触发（模板兜底时上游通常已超时，不再叠加等待）；检查失败不阻断。
                if (not failed and mode == "llm" and not self._offline
                        and intent.type == IntentType.KNOWLEDGE_QUERY):
                    rel = await answer_relevance_check(query, text, intent.type.value)
                    if rel is not None and not rel[0]:
                        checks.append({
                            "name": "answer_relevance",
                            "passed": False,
                            "detail": f"答案未直接回应问题：{rel[1]}",
                        })
                        failed = [c for c in checks if not c["passed"]]
                if failed and mode == "llm" and not self._offline:
                    retry_text, retry_mode = await compose(
                        query=query, intent=intent, results=results, citations=citations,
                        history_text=history_text, summary=summary, profile_text=profile_text,
                        web=(source == "web"),
                        graph_evidence=g_evidence, communities=g_communities,
                        note="上一版没通过校验：" + "、".join(c["detail"] for c in failed) +
                             "。请严格按规则重写，不要重复这些错误。")
                    checks2 = self._answer_checks(retry_text, source, intent, query)
                    if len([c for c in checks2 if not c["passed"]]) < len(failed):
                        text, mode = retry_text, retry_mode
                        checks = checks2
                if out is not None:
                    out.append(self._trace("answer_check",
                                           passed=all(c["passed"] for c in checks),
                                           failed=[c["name"] for c in checks if not c["passed"]]))
                # 答案里先夸的那道菜才是「推荐了它」——按答案正文出现的顺序定
                if snapshot:
                    snapshot["recommended"] = _first_mentioned(text, snapshot["candidates"])
                # ---- 推荐末尾的「为什么先给你这道」不做成正文一句话：实测把这句话
                # 拼进答案正文，忠实性（faithfulness）会从 0.85 掉到 0.59——判官认为
                # 「它在两路都排到了前面」这个说法在引文里没有依据。改成单独发一个 hint
                # 事件，由前端渲染成可点的小提示，不进正文、不影响答案评价。 ----
                if (mode == "llm" and intent.type == IntentType.RECIPE_RECOMMEND
                        and source == "kb" and not give_up):
                    dish = explain_top_dish(snapshot)
                    if dish:
                        # 文案不点名具体菜：答案里先夸的可能不是融合第一名，
                        # 把菜名写进按钮容易和用户看到的内容对不上，点进去再解释更稳。
                        hint_payload = {"dish": dish,
                                        "text": "想知道这道为什么排在这个位置？点这里问我"}
                        if out is not None:
                            out.append(self._trace("explain_hint", dish=dish))
                        yield {"event": "hint", "data": hint_payload}
            if snapshot:
                await save_snapshot(session_id, snapshot)
                if out is not None:
                    out.append(self._trace("snapshot", candidates=len(snapshot["candidates"]),
                                           recommended=snapshot.get("recommended")))
            if emit_trace:
                yield self._trace("answer", mode=mode, source=source,
                                  chars=len(text), history_turns=len(history))

            yield {"event": "citation",
                   "data": {"citations": [c.model_dump() for c in citations],
                            "source": source}}
            yield {"event": "delta", "data": {"text": text}}

            if emit_trace:
                yield self._critic_answer_trace(intent, text, citations)

            if extract_task is not None:
                try:
                    written = await extract_task
                    if emit_trace and written:
                        yield self._trace("profile_write", items=written, user_id=uid)
                except Exception as exc:  # noqa: BLE001
                    log.warning("profile_extract_failed", error=str(exc))

            yield {"event": "done", "data": {"degraded": self._offline, "source": source,
                                             "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}

        except CookRagError as exc:
            log.warning("orchestrator_cookrag_error", code=exc.code, msg=exc.user_message,
                        error=str(exc)[:200])
            yield {"event": "error", "data": exc.to_dict()}
        except Exception as exc:  # noqa: BLE001
            log.exception("orchestrator_unexpected_error")
            yield {"event": "error",
                   "data": {"code": "E_INTERNAL", "message": str(exc), "retryable": False}}

    def _answer_checks(self, text: str, source: str, intent: IntentResult,
                       query: str) -> list[dict]:
        from ..agentic.checks import check_knowledge_answered, style_checks
        results = style_checks(text, web=(source == "web"),
                               exclusions=intent.entities.exclusions or [], query=query)
        ok, detail = check_knowledge_answered(text, query, intent.type.value)
        results.append({"name": "knowledge_answered", "passed": ok, "detail": detail})
        return results

    def _build_snapshot(self, intent: IntentResult, results: list, judge_v: JudgeVerdict,
                        source: str, plan: ChannelPlan, exclusions: list[str]) -> dict | None:
        """把这一轮的决策落成快照。候选只留前 5，足够解释又不会把存储撑大。

    位次/分数/通道取自检索结果的 reranked（已按融合重排排好序），名字从 recipes 表补齐，
    保证解释里说的「第几位」就是用户当时看到的顺序。
    """
        reranked: list[dict] = []
        for r in results:
            if isinstance(r, ToolResult) and (r.trace or {}).get("reranked"):
                reranked = list(r.trace["reranked"])
                break
        if not reranked:
            return None
        recipes = _load_recipes()
        rows: list[dict] = []
        seen: set[str] = set()
        for c in reranked:
            did = c.get("dish_id")
            if not did or did in seen:
                continue
            seen.add(did)
            name = c.get("name") or (recipes.get(did) or {}).get("display_name") or did
            chans = c.get("channels") or ([c["channel"]] if c.get("channel") else [])
            rows.append({"dish_id": did, "name": name, "rank": len(rows) + 1,
                         "score": round(float(c.get("score") or 0.0), 4),
                         "channels": list(chans)})
            if len(rows) >= 5:
                break
        if not rows:
            return None
        cons: list[str] = []
        ent = intent.entities
        if ent.flavor:
            cons.append("/".join(ent.flavor) if isinstance(ent.flavor, list) else str(ent.flavor))
        if ent.time_limit:
            cons.append(f"{ent.time_limit}分钟内")
        if ent.servings:
            cons.append(f"{ent.servings}人份")
        if exclusions:
            cons.append("不吃" + "、".join(map(str, exclusions)))
        return {"intent": intent.type.value, "source": source,
                "channels": list(plan.channels),
                "candidates": rows,
                "constraints": cons,
                "judge": {"verdict": judge_v.verdict, "action": judge_v.action,
                          # JudgeVerdict 没有 reasons 字段，理由在 note、归因在 cause
                          "reasons": [judge_v.note] if judge_v.note else [judge_v.cause]}}

    async def _judge_loop(self, intent: IntentResult, results: list, citations: list,
                          out: list[dict] | None, filters: Filters, plan: ChannelPlan,
                          exclusions: list[str]) -> tuple[list, list, JudgeVerdict]:
        """准入判定 + 最多两轮纠正。返回（过滤后的结果, 引用, 最后一次判定）。"""
        reroute_left, relax_left, rewrite_left = 1, 1, 1
        verdict = JudgeVerdict()
        for round_no in range(1, 3):
            cands = self._candidates(results)
            constraints = {"category": filters.category, "exclusions": exclusions,
                           "max_time": filters.max_time_minutes}
            verdict = await judge(self._judge_query(intent), cands,
                                  constraints=constraints,
                                  expected_category=filters.category,
                                  offline=self._offline,
                                  intent_type=intent.type.value)
            if out is not None:
                out.append(self._trace("judge", **verdict.to_trace()))
            if verdict.usable:
                results, citations = self._keep(results, citations, set(verdict.usable_ids))
                break
            if round_no == 2:
                break
            action = verdict.action
            if action == "reroute" and reroute_left:
                reroute_left = 0
                new_plan = fallback_plan(plan.channels, verdict.cause,
                                         graph_mode=getattr(plan, "graph_mode", "off"))
                if out is not None:
                    out.append(self._trace("reroute", **new_plan.to_trace()))
                results, citations, _ = await self._dispatch(
                    intent, self._judge_query(intent), out, "anon",
                    filters=filters, plan=new_plan)
            elif action == "relax_filters" and relax_left:
                relax_left = 0
                soft = Filters(exclude_ingredients=filters.exclude_ingredients,
                               tenant_id=filters.tenant_id)
                if out is not None:
                    out.append(self._trace("relax_filters", dropped=filters.category))
                results, citations, _ = await self._dispatch(
                    intent, self._judge_query(intent), out, "anon", filters=soft, plan=plan)
            elif action == "rewrite" and rewrite_left:
                rewrite_left = 0
                cands_q = rewrite_query(self._judge_query(intent))
                if cands_q:
                    if out is not None:
                        out.append(self._trace("rewrite", trigger="judge_query_misparsed",
                                               candidates=cands_q, adopted=cands_q[0]))
                    results, citations, _ = await self._dispatch(
                        intent, cands_q[0], out, "anon",
                        filters=Filters(category=filters.category,
                                        exclude_ingredients=filters.exclude_ingredients),
                        plan=plan)
            elif action == "decompose":
                subs = decompose(self._judge_query(intent))
                if subs:
                    if out is not None:
                        out.append(self._trace("decompose", count=len(subs), sub_questions=subs,
                                               adopted=True))
                    merged_results: list = []
                    merged_citations: list = []
                    for sub in subs[:2]:
                        r, c, _ = await self._dispatch(intent, sub["sub"], out, "anon",
                                                      filters=Filters(
                                                          exclude_ingredients=filters.exclude_ingredients),
                                                      plan=plan)
                        merged_results.extend(r)
                        merged_citations.extend(c)
                    results, citations = merged_results, merged_citations
            else:
                break

        # ---- 类目池兜底：语义召不动但库里该类目有一堆可选（「想吃有肉的硬菜」）----
        if not verdict.usable and filters.category and not self._offline:
            pooled = await self._pool_fallback(filters, exclusions, out)
            if pooled is not None:
                results, citations = pooled
                verdict = await judge(
                    self._judge_query(intent), self._candidates(results),
                    constraints={"category": filters.category, "exclusions": exclusions},
                    expected_category=filters.category, offline=self._offline,
                    intent_type=intent.type.value)
                if out is not None:
                    out.append(self._trace("judge", **verdict.to_trace()))
                if verdict.usable:
                    results, citations = self._keep(results, citations, set(verdict.usable_ids))
        return results, citations, verdict

    async def _pool_fallback(self, filters: Filters, exclusions: list[str],
                             out: list[dict] | None):
        """按类目直接从语料池取菜：绕过语义匹配，交给 judge 再判一次。

        「硬菜」这类词在语料里不存在，向量必然召不动，但 meat_dish 类目下有 111 道菜，
        随便挑三道都比「查不到」有用。取不到（类目空池）返回 None，交给联网。
        """
        res = await self._call("pool_recipes", out, categories=filters.category,
                               limit=5, exclude=exclusions,
                               max_time=filters.max_time_minutes)
        t = res.trace or {}
        if out is not None:
            out.append(self._trace("pool", categories=filters.category,
                                   pool_size=t.get("pool_size", 0),
                                   ok=res.ok, count=len(res.data or []) if res.ok else 0))
        if not res.ok or not res.data:
            return None
        return [res], list(res.citations)

    @staticmethod
    def _judge_query(intent: IntentResult) -> str:
        """给 judge 看的问题：优先用菜名/实体还原，避免把 HyDE 的假设文本当成用户问题。"""
        ent = intent.entities
        if ent.dish_name:
            return f"{ent.dish_name}怎么做" if intent.type == IntentType.RECIPE_DETAIL else ent.dish_name
        if ent.ingredients:
            return "、".join(ent.ingredients[:3]) + " 能做什么菜"
        return "想吃点合适的菜"

    def _prelude_traces(self, query: str, intent: IntentResult, plan: ChannelPlan,
                        categories: list[str]) -> list[dict]:
        """检索前链路记录：改写 / 分解 / 通道计划。"""
        out: list[dict] = []
        rewrite_should, trigger = should_rewrite(query)
        if rewrite_should:
            out.append(self._trace(
                "rewrite", trigger=trigger, original=query,
                candidates=rewrite_query(query), adopted=False))
        if should_decompose(query):
            subs = decompose(query)
            out.append(self._trace("decompose", count=len(subs), sub_questions=subs, adopted=False))
        out.append(self._trace("route", **{**plan.to_trace(), "categories": categories}))
        return out

    def _critic_answer_trace(self, intent: IntentResult, answer: str, citations: list) -> dict:
        v = critic_answer_evaluate(answer, citations,
                                   exclusions=intent.entities.exclusions or [])
        return self._trace("critic_answer", accepted=v.accepted, action=v.action,
                           failed_checks=v.failed_checks)

    def _append_retrieval_trace(self, query: str, res: ToolResult,
                                out: list[dict] | None,
                                rerank_query: str | None = None) -> RetrievalVerdict | None:
        t = res.trace or {}
        reranked = t.get("reranked", [])
        gstats = t.get("graph_stats") or {}
        if out is not None:
            out.append(self._trace("retrieve",
                                   query=query[:80],
                                   channels=t.get("channels", []),
                                   channel_counts=t.get("channel_counts", {}),
                                   latency_ms=t.get("latency_ms", {}),
                                   filtered_out=t.get("filtered_out", 0),
                                   filters_relaxed=t.get("filters_relaxed", False),
                                   notes=t.get("notes", []),
                                   graph_mode=t.get("graph_mode", "off")))
            if gstats:
                # 图通道三段：链接 / 局部 / 全局，各自耗时与命中数
                link = gstats.get("link") or {}
                if link:
                    out.append(self._trace("graph_link",
                                           method=link.get("method", {}),
                                           ingredients=link.get("ingredients", []),
                                           tools=link.get("tools", []),
                                           techniques=link.get("techniques", []),
                                           unresolved=link.get("unresolved", []),
                                           latency_ms=gstats.get("link_ms", 0)))
                local = gstats.get("local")
                if local:
                    out.append(self._trace("graph_local", **local,
                                           latency_ms=gstats.get("local_ms", 0),
                                           backend=gstats.get("backend", "memory")))
                glob = gstats.get("global")
                if glob:
                    out.append(self._trace("graph_global", **glob,
                                           latency_ms=gstats.get("global_ms", 0),
                                           communities=gstats.get("communities", [])))
                if gstats.get("evidence_chars"):
                    out.append(self._trace("graph_budget",
                                           evidence_chars=gstats["evidence_chars"],
                                           triples=len(t.get("graph_evidence") or []),
                                           pinned=len(t.get("pinned") or [])))
            out.append(self._trace("rerank",
                                   method=self._rerank_method(),
                                   query=(rerank_query or query)[:60],
                                   degraded=t.get("degraded", False),
                                   candidates=reranked))
        if not t:
            return None
        hits = [Hit(dish_id=c.get("dish_id", ""), channel=c.get("channel", "vector"),
                    score=float(c.get("score", 0.0))) for c in reranked]
        v = critic_retrieval_evaluate(query, hits, ignore_score=bool(t.get("degraded")))
        if out is not None:
            out.append(self._trace("critic_retrieval", sufficient=v.sufficient,
                                   action=v.action, hits=len(hits), used=v.used,
                                   reasons=v.reasons))
        return v

    @staticmethod
    def _graph_payload(results: list) -> tuple[list[dict], list[dict]]:
        """从工具结果里收图证据与社区摘要，供答案提示词的三段式证据使用。"""
        evidence: list[dict] = []
        communities: list[dict] = []
        seen: set[tuple] = set()
        for r in results or []:
            t = getattr(r, "trace", None) or (r.get("trace") if isinstance(r, dict) else None) or {}
            for e in t.get("graph_evidence") or []:
                key = (e.get("dish_id"), e.get("rel"), e.get("tail"))
                if key in seen:
                    continue
                seen.add(key)
                evidence.append(e)
            for c in (t.get("graph_stats") or {}).get("communities") or []:
                if c not in communities:
                    communities.append(c)
        return evidence, communities

    async def _call(self, name: str, out: list[dict] | None, **kwargs: Any) -> ToolResult:
        res = await self.tools.call(name, **kwargs)
        if out is not None:
            out.append(self._trace("tool_call", tool=name, ok=res.ok))
        return res

    async def _dispatch(self, intent: IntentResult, query: str,
                        out: list[dict] | None, uid: str = "anon",
                        filters: Filters | None = None, plan: ChannelPlan | None = None,
                        rerank_query: str | None = None):
        ent = intent.entities
        if intent.type == IntentType.RECIPE_DETAIL:
            return await self._detail(intent, query, out, plan=plan,
                                      rerank_query=rerank_query)
        if intent.type == IntentType.PORTION_CALC:
            return await self._portion(intent, query, out)
        if intent.type == IntentType.INGREDIENT_SUBSTITUTE:
            ing = ent.ingredients[0] if ent.ingredients else query[:6]
            res = await self._call("list_substitutes", out, ingredient=ing)
            return [res], res.citations, None
        if intent.type == IntentType.PREFERENCE_UPDATE:
            res = await self._call("write_memory", out, user_id=uid,
                                   key="preference", value=query)
            return [res], [], None
        if intent.type == IntentType.MEAL_PLAN:
            res = await self._call("meal_plan", out, days=1, meals=3,
                                   filters=filters or make_filters(ent))
            return [res], res.citations, None
        # 推荐 / 知识：检索（带通道计划）
        f = filters or make_filters(ent)
        include_kb = intent.type == IntentType.KNOWLEDGE_QUERY
        channels = plan.channels if plan else None
        res = await self._call("search_recipes", out, query=query, filters=f, top_k=5,
                               include_knowledge=include_kb,
                               vegetarian=_is_veg(query, ent.exclusions),
                               channels=channels, rerank_query=rerank_query,
                               graph_mode=(plan.graph_mode if plan else "off"),
                               extra_terms=list(ent.ingredients or []))
        v = self._append_retrieval_trace(query, res, out, rerank_query=rerank_query)
        return [res], res.citations, v

    async def _detail(self, intent: IntentResult, query: str, out: list[dict] | None,
                      plan: ChannelPlan | None = None, rerank_query: str | None = None):
        matches = _resolve_dish_ids(intent.entities.dish_name)
        if matches:
            res = await self._call("get_recipe_by_id", out, dish_id=matches[0]["dish_id"])
            return ([res, {"matches": matches}], res.citations,
                    RetrievalVerdict(True, "accept", ["exact_dish_match"]))
        # 精确菜名未命中时（同义/口语，如「番茄炒鸡蛋」vs「西红柿炒鸡蛋」）走语义检索取最相关一道
        res = await self._call("search_recipes", out, query=query, top_k=1,
                               channels=plan.channels if plan else None,
                               rerank_query=rerank_query,
                               graph_mode=("local" if plan and plan.graph_mode != "off" else "off"))
        v = self._append_retrieval_trace(query, res, out, rerank_query=rerank_query)
        if res.data:
            det = await self._call("get_recipe_by_id", out, dish_id=res.data[0]["dish_id"])
            return [det], det.citations, v
        return [{"fallback": "未找到该菜"}], [], v or RetrievalVerdict(False, "expand", ["empty_hits"])

    async def _portion(self, intent: IntentResult, query: str, out: list[dict] | None):
        if intent.entities.servings is None:
            return [{"fallback": "需要菜名和人数才能换算"}], [], None
        matches = _resolve_dish_ids(intent.entities.dish_name)
        if matches:
            dish_id = matches[0]["dish_id"]
        else:
            res = await self._call("search_recipes", out, query=query, top_k=1)
            self._append_retrieval_trace(query, res, out)
            if not res.data:
                return [{"fallback": "未找到该菜"}], [], None
            dish_id = res.data[0]["dish_id"]
        det = await self._call("get_recipe_by_id", out, dish_id=dish_id)
        cal = await self._call("calc_portion", out, dish_id=dish_id,
                               servings=intent.entities.servings)
        return [det, cal], det.citations, None


def _history_text(history: list[dict]) -> str:
    if not history:
        return ""
    lines = []
    for m in history[-6:]:
        role = "用户" if m.get("role") == "user" else "助手"
        text = (m.get("content") or "").strip().replace("\n", " ")
        if text:
            lines.append(f"{role}：{text[:120]}")
    return "\n".join(lines)


async def _extract_and_store(user_id: str, query: str, session_id: str | None) -> list[dict]:
    """P4：从这轮用户话里抽偏好，带原句证据写入画像（LLM 判定，失败静默）。"""
    from ..llm.client import get_llm
    prompt = (
        "只抽取用户「长期稳定」的饮食偏好，只输出 JSON，没有就给空数组。格式："
        '{"dislike":[],"allergy":[],"like":[],"diet":[],"cuisine":[]}\n'
        "dislike=明确不吃/讨厌的食材；allergy=过敏食材；like=明确爱吃的食材或口味；"
        "diet=明确的长期约束（减脂、控糖、低盐、素食者、医生要求的忌油等）；cuisine=偏好菜系。\n"
        "注意：当下想吃什么（比如「来点素菜」「今天想吃肉」）不算长期偏好，不要记；"
        "只是问某道菜怎么做、也不带喜恶的，不要记；不确定的不要记。\n"
        f"原句：{query}"
    )
    raw = await get_llm().generate("你是信息抽取器，只输出 JSON。", prompt, fast=True)
    data = _parse_json(raw)
    if not data:
        return []
    items = []
    for kind in ("dislike", "allergy", "like", "diet", "cuisine"):
        for v in (data.get(kind) or [])[:6]:
            if isinstance(v, str) and v.strip():
                items.append({"kind": kind, "value": v.strip(), "confidence": 0.8})
    if not items:
        return []
    rows = await get_profile_store().upsert_items(
        user_id, items, source=(session_id or "chat"), evidence=query[:160],
        # 从对话里现抽的东西一律进「猜猜是什么」，等用户在页面上确认后才真正参与过滤
        origin="inferred",
        status="active" if any(i["kind"] == "allergy" for i in items) else "pending",
    )
    return [{"kind": r.get("kind"), "value": r.get("value")} for r in rows]


def _parse_json(raw: str) -> dict | None:
    if not raw:
        return None
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end < 0:
            return None
        return __import__("json").loads(raw[start:end + 1])
    except Exception:  # noqa: BLE001
        return None
