"""编排器主流程（P3 Agentic）：意图 → 记忆 → 路由 → 检索 → LLM 准入 → 纠正 → 作答 → 后校验。

链路（emit_trace=True 时逐段下发）：
memory → profile → intent(ft/复核/重试) → clarify? → route(通道) → hyde? → retrieve → rerank
→ critic_retrieval（硬信号，留档）→ judge（准入判定 + 归因）→（纠正：换通道/放宽/改写/分解）
→（仍不可用则联网，并标注来源）→ answer → answer_check → critic_answer

预算护栏：检索侧纠正最多 2 轮、换通道最多 1 次、改写最多 1 次；超预算直接联网或坦白。
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from ..agentic.clarify import check as clarify_check
from ..agentic.critic_answer import AnswerVerdict, within_limits
from ..agentic.critic_answer import evaluate_async as critic_answer_evaluate_async
from ..agentic.critic_retrieval import RetrievalVerdict
from ..agentic.critic_retrieval import evaluate as critic_retrieval_evaluate
from ..agentic.decompose import decompose
from ..agentic.explain import explain as explain_decision
from ..agentic.explain import explain_top_dish, is_explain_request
from ..agentic.hyde import expand as hyde_expand
from ..agentic.hyde import expand_terms as hyde_terms
from ..agentic.judge import JudgeVerdict, judge
from ..agentic.query_plan import QueryPlan, plan_query
from ..agentic.rewrite import rewrite as rewrite_query
from ..agentic.router import ChannelPlan, complexity, fallback_plan, plan_channels
from ..agentic.router import decide as route_decide
from ..common.errors import CookRagError, EInternal
from ..common.logging import get_logger, new_trace_id, set_trace_id
from ..common.models import Citation, Filters, Hit, IntentResult, IntentType, ToolResult
from ..intent.classifier import IntentRouter, classify_rule
from ..intent.lexicon import infer_categories
from ..memory.candidate import blocked_by_mute, mute_variants, valid_candidate
from ..memory.context import (
    ContextBudget,
    estimate_tokens,
    resolve_anaphora,
    rolling_summary,
    session_history,
    trim_to_tokens,
)
from ..memory.decision import last_snapshot, save_snapshot
from ..memory.profile import get_profile_store, hard_exclusions, mute_expired, profile_prompt
from ..retrieval.ingredient_family import dish_satisfies, has_ingredient
from ..retrieval.preference import preference_terms as profile_preference_terms
from ..security.tenant import apply_tenant, resolve_tenant
from ..settings import get_settings
from ..tools.recipe import _load_recipes, is_dish
from ..tools.registry import get_registry, make_filters
from .answer import clarify_answer, compose, filter_used_citations, give_up_answer
from .render import meta_answer, render_answer

log = get_logger("orchestrator")

_RETRYABLE = (IntentType.RECIPE_RECOMMEND, IntentType.KNOWLEDGE_QUERY, IntentType.RECIPE_DETAIL)
# 原理型问句：出现这些词说明用户在问「为什么」，本地菜谱只有做法、给不了道理
_WHY = re.compile(r"为什么|为啥|原理|原因|道理|科学|依据|是什么作用")
# 追问里出现这些词，说明用户是在问上一道菜的具体细节（盐量/火候/步骤/替代）
_FOLLOWUP = re.compile(r"(盐|糖|油|火候|时间|多久|几分钟|步骤|用料|多少|怎么|能不能|可以|替代|代替|换成|不放|要不要)")
# 指代词：上一轮没有可指代的菜时不能硬答（「这道菜怎么做」→ 随机推一道）
_ANAPHORA = re.compile(r"(这道|那道|这个菜|那个菜|它)")
# 有明确话题时，哪些短追问算「在问这道菜」（用于把判歪的意图掰回做法类）
_CONTEXT_ASK = re.compile(r"(要不要|能不能|可以|怎么|多少|几分钟|多久|放|加|够|吗|呢)")
_SUBSTITUTE_ASK = re.compile(r"(替代|代替|换成|用什么换|买不到)")


def _follow_up_dish(query: str, history: list[dict]) -> str | None:
    """「那它要多少盐」这类追问直接锁定上一道菜，避免再去全库瞎检索。"""
    if not _FOLLOWUP.search(query):
        return None
    from ..memory.conversation import last_dish
    return last_dish(history)


def _mentions_dish(text: str, dish: str | None) -> bool:
    """这句话还在说这道菜吗（全名或任意两字片段）。"""
    if not dish or not text:
        return False
    if dish in text:
        return True
    return any(dish[i:i + 2] in text for i in range(len(dish) - 1))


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


_CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
           "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


def parse_course_slots(query: str) -> list[dict]:
    """把「三菜一汤」「两荤一素一汤」解析成席面槽位。

    此前配餐一律拆成早餐/午餐/晚餐各一道，用户要的「三菜一汤」根本没被理解，
    答案只能拿一粥一汤凑数，还反过来解释成「资料里没有热菜」。
    """
    q = query or ""
    m_dish = re.search(r"([一二两三四五六\d])\s*菜", q)
    m_soup = re.search(r"([一二两三四五六\d])\s*汤", q)
    m_meat = re.search(r"([一二两三四\d])\s*荤", q)
    m_veg = re.search(r"([一二两三四\d])\s*素", q)
    if not m_dish and not m_soup and not m_meat and not m_veg:
        return []
    n_dish = _CN_NUM.get(m_dish.group(1), 3) if m_dish else 0
    if not m_dish and (m_meat or m_veg):
        # 「一荤一素」这种说法没写总菜数，荤素相加就是席面数
        n_dish = sum(_CN_NUM.get(m.group(1), 1) for m in (m_meat, m_veg) if m)
    # 「不要汤汤水水」「别弄汤」是排除项，不能因为出现「汤」字就硬配一道汤
    no_soup = re.search(r"(不要|不用|别|不吃|不喝|免)[^，。；]{0,4}汤", q)
    n_soup = (_CN_NUM.get(m_soup.group(1), 1) if m_soup
              else (1 if ("汤" in q and not no_soup) else 0))
    n_dish = max(0, min(n_dish, 6))
    n_soup = max(0, min(n_soup, 2))
    n_meat = _CN_NUM.get(m_meat.group(1), 0) if m_meat else -1
    n_veg = _CN_NUM.get(m_veg.group(1), 0) if m_veg else -1
    if n_meat < 0 and n_veg < 0:
        n_meat = max(1, (n_dish + 1) // 2)
        n_veg = max(0, n_dish - n_meat)
    elif n_meat < 0:
        n_meat = max(0, n_dish - n_veg)
    elif n_veg < 0:
        n_veg = max(0, n_dish - n_meat)

    slots: list[dict] = []
    for i in range(n_meat):
        # 「荤菜」包括鱼虾蟹；只锁 meat_dish 会让「三菜一汤」把清蒸鲈鱼漏在槽位外。
        slots.append({"goal": f"第{i + 1}道荤菜",
                      "categories": ["meat_dish", "aquatic"]})
    for i in range(n_veg):
        slots.append({"goal": f"第{i + 1}道素菜", "categories": ["vegetable_dish"]})
    for i in range(n_soup):
        slots.append({"goal": f"第{i + 1}道汤", "categories": ["soup"]})
    return slots
# 只有句子里出现明确的偏好信号才值得花一次 LLM 抽取，否则纯属浪费并制造噪声
_PREF_SIGNAL = re.compile(r"(喜欢|爱吃|不吃|不要|忌|过敏|少放|多放|清淡|重口|减脂|低盐|低糖|"
                          r"素食|素菜|每次|以后|受不了|讨厌)")


def _is_veg(query: str, exclusions: list[str] | None = None) -> bool:
    if _VEG.search(query):
        return True
    return any("素" in e for e in (exclusions or []))


# 代下单/代付/叫外卖这类「替用户执行交易」的请求，助手没有这样的能力，
# 必须在路由之前就明确拒绝——routing.yaml 里「外卖」会命中 web，
# 放过去就会被改判成「推荐菜」，变成假装帮忙的答非所问。
_ORDER_ASK = re.compile(
    r"(帮我|给我|替我|麻烦你?).{0,8}(点(一份|个|份|外卖)|订(一?份|.{0,2}(位|座|餐))|下单|付款|支付)|"
    r"(外卖|点餐|打车|订位|订座).{0,10}(送到|送我|上门)")
_ORDER_REFUSAL = ("这个忙我帮不上：我没法替你在外卖平台下单、付款，也不知道你的地址和账号。"
                  "想吃现成的直接用外卖 App 点最稳；如果要我帮你在家做，"
                  "我可以推荐几道 20 分钟内能搞定的菜。")


def _alias_dish(name: str | None, active: str | None = None) -> str | None:
    """库里没有同名菜时，按「包含关系」找一个可用的菜名。

    「红烧肉」在库里拆成南派/徽派/湖南家常/简易四个版本，精确匹配会落空，
    追问「换酒之后红烧肉步骤要改吗」就会去全库瞎检索。优先沿用正在聊的版本，
    否则取最短的包含项（最接近用户说法）。
    """
    if not name or len(name) < 2:
        return None
    names = {str(r["display_name"]) for r in _load_recipes().values()
             if r.get("display_name")}
    hits = [n for n in names if name in n]
    if not hits:
        return None
    if active and active in hits:
        return active
    return sorted(hits, key=lambda n: (len(n), n))[0]


def _resolve_dish_ids(name: str | None) -> list[dict]:
    """按展示名精确匹配 dish_id；同名多版本全部返回（规格 3.3 陷阱）。

    tips/ 下的《微波炉》《食品安全》也带 display_name，但它们不是菜：一旦被当成
    菜名，就会存进 active_dish 并把整轮追问带偏（「米饭要不要前一晚装好」被答成
    微波炉使用说明的泛化套用）。知识文档只走检索通道。
    """
    if not name:
        return []
    recipes = _load_recipes()
    return [r for r in recipes.values()
            if is_dish(r) and (r["display_name"] == name or r["name"] == name)][:6]


_SAFETY = re.compile(r"(溅|烫|安全|危险|起火|冒烟|烧焦|糊锅|防)")
_VERSION_ASK = re.compile(r"(版本|该看哪|选哪一?个|挑哪一?个)")
# 库里把「微波炉」单独收成了一条做法说明，不是菜，不能当版本选项给用户点。
_KITCHENWARE = {"微波炉", "烤箱", "电饭煲", "高压锅", "空气炸锅", "蒸箱", "电磁炉"}


def _version_choices(query: str) -> list[str]:
    """用户在一组同名版本之间挑不定时要展示的选项。

    两种命中：① 句子里直接写出了已知菜名（「有鸡蛋羹、微波炉鸡蛋羹」）；
    ② 只写了版本前缀，共同词根出现在句子里（「南派、徽派、湖南家常和简易四个版本」
    句中有「红烧肉」）。问「有什么区别」的是比较题，交给正常作答，不追问。
    """
    q = query or ""
    if not _VERSION_ASK.search(q) or "区别" in q:
        return []
    names = {r["display_name"] for r in _load_recipes().values()
             if r.get("display_name") and len(r["display_name"]) >= 2} - _KITCHENWARE
    hit = {n for n in names if n in q}
    # 共同词根：至少被两个菜名共有的后缀，且出现在这句话里。只看 3 字以上，
    # 免得「蛋」「肉」这种单字把不相干的菜凑成一堆。
    suffix_count: dict[str, int] = {}
    for n in names:
        for size in (3, 4, 5):
            if len(n) >= size:
                suffix_count[n[-size:]] = suffix_count.get(n[-size:], 0) + 1
    shared = {t for t, c in suffix_count.items() if c >= 2 and t in q}
    hit |= {n for n in names if any(t in n for t in shared)}
    if len(hit) < 2:
        return []
    return sorted(hit, key=len, reverse=True)[:6]


async def run_chat(query: str, session_id: str | None = None,
                   emit_trace: bool = False, user_id: str | None = None,
                   pre_intent: IntentResult | None = None,
                   pre_trace: list[dict] | None = None,
                   mode: str | None = None) -> AsyncIterator[dict]:
    trace_id = new_trace_id()
    set_trace_id(trace_id)
    t0 = time.perf_counter()
    orch = Orchestrator()
    async for ev in orch.run(query, session_id, emit_trace=emit_trace, user_id=user_id,
                             pre_intent=pre_intent, pre_trace=pre_trace, mode=mode):
        ev.setdefault("trace_id", trace_id)
        # trace 事件在生成时已带相对时间；其余事件在真正下发时补一个。
        # 统一用 Orchestrator 的 t0：在 run 开始时会重置，和 trace 事件同一时间基准；
        # 用 run_chat 自己的 t0 会差几毫秒，导致同毫秒事件排序错乱。
        if "ts_ms" not in ev:
            data = ev.get("data")
            if isinstance(data, dict) and isinstance(data.get("ts_ms"), (int, float)):
                ev["ts_ms"] = data["ts_ms"]
            else:
                base = getattr(orch, "_t0", t0)
                ev["ts_ms"] = round((time.perf_counter() - base) * 1000, 3)
        yield ev


class Orchestrator:
    def __init__(self) -> None:
        self.router = IntentRouter()
        self.tools = get_registry()
        self._offline = get_settings().offline_mode
        self._t0 = time.perf_counter()

    def _trace(self, span: str, **data: Any) -> dict:
        # 服务端生成时间：trace 事件会被缓冲到本轮结束才下发，前端不能用收包时间
        # 当发生时间；这里记录相对本轮开始的毫秒数，前端按它排序和显示。
        t0 = getattr(self, "_t0", None)
        ts_ms = round((time.perf_counter() - t0) * 1000, 3) if t0 else 0.0
        return {"event": "trace", "data": {"span": span, "ts_ms": ts_ms, **data}}

    def _rerank_method(self) -> str:
        try:
            cfg_model = (get_settings().retrieval_cfg.get("rerank") or {}).get("model")
            if cfg_model:
                return str(cfg_model)
            return Path(get_settings().rerank_model_path).name
        except Exception:  # noqa: BLE001
            return "rerank"

    # ---------- 候选整理 ----------
    def _dish_absent(self, intent: IntentResult, results: list) -> bool:
        """用户点名要的菜在候选里完全对不上 → 库里没有这道菜。"""
        name = (intent.entities.dish_name or "").strip()
        if not name or intent.type not in _RETRYABLE:
            return False
        from ..agentic.judge import corpus_names, dish_absent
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
                    "steps": [s.get("action") for s in (rec.get("steps") or [])][:6],
                    # 知识文档没有用料步骤，judge 只看到「如何洗碗」这个名字会判 irrelevant，
                    # 看不到正文里讲的正是案板生熟分开与交叉污染。给一段开头让它有据可判。
                    "snippet": (rec.get("intro") or "")[:600] if "tips" in (rec.get("category") or [])
                    else "",
                })
        # 同一个菜可能同时来自 search 与详情，去重保序
        seen: set[str] = set()
        uniq: list[dict] = []
        for c in out:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            uniq.append(c)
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
            elif r.trace and r.trace.get("matches"):
                # 同名多版本提示：没有引用也没有 dish_id，按 id 过滤时不能丢
                kept_results.append(r)
            elif not r.ok and r.message:
                # 检索未命中的兜底说明（ToolResult 契约），留着让渲染层出人话
                kept_results.append(r)
            elif r.citations:
                kept_results.append(r)
        return kept_results, [c for c in citations if c.dish_id in ids or c.source == "web"]

    def _validate_usable(self, ids: list[str], filters: Filters) -> list[str]:
        """judge 放行后再过一遍确定性硬约束。

        判官会把「炸酱面」放进牛肉题的 usable_ids，也可能忽略海鲜/蒜忌口。
        这里按食材族、类目、厨具、时长重新校验，避免只靠 LLM 守安全线。
        """
        recipes = _load_recipes()
        kept: list[str] = []
        for did in ids:
            rec = recipes.get(did)
            if not rec:
                continue
            if "tips" in (rec.get("category") or []):
                kept.append(did)
                continue
            if dish_satisfies(rec, filters):
                kept.append(did)
        return kept

    def _guard_verdict(self, verdict: JudgeVerdict, results: list, filters: Filters,
                       out: list[dict] | None) -> JudgeVerdict:
        """校验 judge 的 usable_ids；全被否掉时用确定性排序保底。"""
        cand_ids = [str(c["id"]) for c in self._candidates(results)]
        all_ids = list(dict.fromkeys(cand_ids + list(verdict.usable_ids)))
        valid_all = set(self._validate_usable(all_ids, filters))
        valid = [d for d in verdict.usable_ids if d in valid_all]
        fallback = False
        # 只有在用户给了硬条件时才用确定性候选保底；没有条件的推荐/知识题
        # 仍以 judge 的「不可用」为准，避免拿一堆不相关候选硬答。
        constrained = bool(filters.include_ingredients or filters.category
                           or filters.max_time_minutes or filters.tools)
        if not valid and cand_ids and constrained:
            valid = [d for d in cand_ids if d in valid_all][:3]
            fallback = bool(valid)
        dropped = [d for d in verdict.usable_ids if d not in valid_all]
        if out is not None and (dropped or fallback):
            out.append(self._trace("judge_guard", dropped=dropped[:6],
                                   kept=valid[:6], fallback=fallback))
        verdict.usable_ids = valid
        return verdict

    async def run(self, query: str, session_id: str | None = None,
                  emit_trace: bool = False, user_id: str | None = None,
                  pre_intent: IntentResult | None = None,
                  pre_trace: list[dict] | None = None,
                  mode: str | None = None) -> AsyncIterator[dict]:
        out: list[dict] | None = [] if emit_trace else None
        t_run = time.perf_counter()
        self._t0 = t_run
        try:
            s = get_settings()
            uid = user_id or s.user_default_id

            # ---- 短期记忆：读历史 + 滚动摘要 + 指代补全 ----
            # Redis 丢了也能从 PG 会话存档回灌；rolling_summary 按内容指纹滚动更新
            history = await session_history(session_id, query, user_id=user_id)
            summary = await rolling_summary(session_id, history, query=query, user_id=user_id)
            resolved, changed = resolve_anaphora(query, history)
            # 当前在聊的菜：优先读结构化会话状态，其次才是扫历史文本兜底
            from ..memory.conversation import get_active_dish
            active_dish = await get_active_dish(session_id, uid)
            # 上一轮敲定的配餐菜单：「剩下的鸡翅」要能对回菜单里的可乐鸡翅，
            # 不能只认 active_dish（那一轮可能已经切到别的菜上了）。
            plan_mem = None
            if session_id:
                from ..memory.store import get_session_store
                plan_mem = await get_session_store().get_state(session_id, "meal_plan", uid=uid)
            if out is not None:
                out.append(self._trace("memory", turns=len(history),
                                       summarized=bool(summary),
                                       resolved_query=resolved if changed else None))

            # ---- 自解释（P0）：问「为什么先推荐这道」，只读上一轮决策快照，不重新检索 ----
            snap = await last_snapshot(session_id, user_id=uid)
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
            store_profile = get_profile_store()
            try:
                # 「别再提」到期自动放回待确认，口味会变，禁令不该永久
                await store_profile.expire_mutes(uid)
            except Exception:  # noqa: BLE001
                pass
            profile_items = await store_profile.list_items(uid)
            try:
                await store_profile.decay(uid)
            except Exception:  # noqa: BLE001
                pass
            unban_items: list[dict] = []
            try:
                # 叫停之后又提到它几次？够次数就在对话里直接弹「要解除吗」确认卡
                unban_items = await store_profile.note_muted_mentions(uid, query)
                if unban_items and out is not None:
                    out.append(self._trace("unban_suggestion",
                                           terms=[str(u.get("value")) for u in unban_items]))
            except Exception:  # noqa: BLE001
                unban_items = []
            if unban_items:
                yield {"event": "unban",
                       "data": {"items": [
                           {"id": int(u["id"]), "value": u.get("value"),
                            "kind": u.get("kind"),
                            "mute_hits": int(u.get("mute_hits") or 0)}
                           for u in unban_items]}}
            # 画像偏好只用于排序加权，不进入硬过滤；未确认的推测项不会到这里。
            pref_terms = profile_preference_terms(profile_items)
            if out is not None:
                out.append(self._trace("profile", user_id=uid, items=len(profile_items),
                                       exclusions=hard_exclusions(profile_items),
                                       preference_terms=pref_terms[:8]))

            # ---- 查询理解：LLM 判断清晰度，模糊才结合记忆改写；复杂才拆子问题 ----
            # 放在意图之前：分类器拿到的是「补全后」的问句，而不是「它怎么做」这种
            # 离开上下文就无法判断的短句。离线/模型失败时退回规则，不做破坏性改写。
            raw_query = query
            qp = QueryPlan(source="skip_vision" if pre_intent is not None else "rule")
            if pre_intent is None:
                try:
                    qp = await plan_query(
                        query, resolved=resolved,
                        history_text=_history_text(history[-6:]),
                        summary=summary,
                        profile_text=profile_prompt(profile_items),
                        offline=self._offline)
                except Exception as exc:  # noqa: BLE001
                    log.warning("query_plan_exception", error=str(exc)[:120])
                    qp = QueryPlan(source="fallback", reason=f"查询理解失败：{type(exc).__name__}")
                if qp.rewritten:
                    query = qp.rewritten
                    resolved = qp.rewritten
            if out is not None:
                out.append(self._trace("query_plan", **qp.to_trace()))
                if qp.rewritten:
                    out.append(self._trace("rewrite", trigger="llm_clarify",
                                           original=raw_query, candidates=[qp.rewritten],
                                           adopted=True, reason=qp.reason))
                if qp.complex:
                    out.append(self._trace(
                        "decompose", count=len(qp.sub_questions),
                        sub_questions=[{"sub": s, "parallel": True}
                                       for s in qp.sub_questions],
                        adopted=True, source=qp.source))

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

            # 追问里把正在聊的菜说成简称（「土豆丝要多细」指的就是酸辣土豆丝）：
            # 这种简称既查不到同名菜谱，又会挡住下面的话题延续，先归一到 active_dish。
            if (active_dish and intent.entities.dish_name
                    and not _resolve_dish_ids(intent.entities.dish_name)
                    and len(intent.entities.dish_name) >= 2
                    and (intent.entities.dish_name in active_dish
                         or active_dish in intent.entities.dish_name)):
                intent.entities.dish_name = active_dish

            # 实体抽取会把「鸡蛋」「土豆」这类食材也当菜名。若该词只是语料里的
            # 常见食材（库里没有同名菜），必须丢弃：否则它既挡住话题延续，
            # 又会让后续按菜名精确查找落空。真正库外的菜名（如「惠灵顿牛排」）
            # 不在食材表里，保持原样走「库里没有」分支。
            if intent.entities.dish_name and not _resolve_dish_ids(intent.entities.dish_name):
                from ..tools.registry import _known_ingredients
                if intent.entities.dish_name in _known_ingredients():
                    # 食材不能只丢掉：丢掉后 include_ingredients 为空，
                    # 「想吃牛肉」就退化成没有约束的泛推荐。
                    if intent.entities.dish_name not in intent.entities.ingredients:
                        intent.entities.ingredients.append(intent.entities.dish_name)
                    intent.entities.dish_name = None
                else:
                    # 实体可能是一整段短语（「换酒之后，红烧肉」）：先取最后一个分句
                    raw = intent.entities.dish_name
                    tail = re.split(r"[，,。；;、\s]|之后|以后|然后", raw)[-1].strip()
                    if tail and tail != raw and _resolve_dish_ids(tail):
                        intent.entities.dish_name = tail
                    else:
                        alias = _alias_dish(tail or raw, active_dish)
                        if alias:
                            intent.entities.dish_name = alias

            # 菜单延续：追问里提到菜单中的菜（哪怕只是简称「鸡翅」），先把菜名补上
            if (plan_mem and not intent.entities.dish_name and len(query or "") <= 30
                    and intent.type in (IntentType.KNOWLEDGE_QUERY, IntentType.RECIPE_DETAIL,
                                        IntentType.PORTION_CALC)):
                for p in (plan_mem if isinstance(plan_mem, list) else []):
                    n = str(p.get("name") or "")
                    if not n:
                        continue
                    if n in query or any(n[i:i + 2] in query for i in range(len(n) - 1)):
                        intent.entities.dish_name = n
                        break

            # 多轮话题延续：「鸡蛋要打到什么程度」「小电锅火力够吗」这类追问没有
            # 菜名也没有「它/这道菜」，但上一轮正在聊某道菜。此前只有指代被补全
            # （changed=True）才继承菜名，于是这类追问会去全库瞎检索（番茄炒蛋的
            # 追问被鸡蛋花、如何洗碗命中）。知识/做法类短问句按「正在聊的菜」检索。
            ctx_dish = None
            if (active_dish and len(query or "") <= 30
                    and (not intent.entities.dish_name
                         or intent.entities.dish_name == active_dish)):
                # 有明确话题时的短追问：意图可能被判成知识/替代/超范围，但语义都是
                # 在问「这道菜」的事。先把意图掰回做法类，再交给对应路径作答。
                ctx_dish = active_dish
                if intent.type == IntentType.OUT_OF_SCOPE and _CONTEXT_ASK.search(query or ""):
                    intent.type = IntentType.RECIPE_DETAIL
                    intent.entities.dish_name = ctx_dish
                elif intent.type == IntentType.INGREDIENT_SUBSTITUTE \
                        and not _SUBSTITUTE_ASK.search(query or ""):
                    intent.type = IntentType.RECIPE_DETAIL
                    intent.entities.dish_name = ctx_dish
            elif (intent.type in (IntentType.KNOWLEDGE_QUERY, IntentType.RECIPE_DETAIL,
                                  IntentType.PORTION_CALC)
                  and not intent.entities.dish_name and len(query or "") <= 30 and history):
                from ..memory.conversation import last_dish
                ctx_dish = last_dish(history)
            # 做法/份量类追问可以直接落到这道菜上：原文就在库里，没必要再全库检索。
            if ctx_dish and intent.type in (IntentType.RECIPE_DETAIL, IntentType.PORTION_CALC) \
                    and not intent.entities.dish_name:
                intent.entities.dish_name = ctx_dish
            # 有明确话题时，短追问不该再被「没太懂你的意思」拦下：
            # 「要不要放糖？」在聊着西红柿炒鸡蛋的上下文里含义是明确的。
            if ctx_dish and intent.unclear:
                intent.unclear = False
            if out is not None:
                out.append(self._trace("context", active_dish=active_dish,
                                       ctx_dish=ctx_dish, intent=intent.type.value,
                                       dish_name=intent.entities.dish_name))
            yield {"event": "intent", "data": {
                "type": intent.type.value,
                "confidence": round(intent.confidence, 3),
                "entities": intent.entities.model_dump(),
                "resolved_query": resolved if changed else None,
                "source": intent.source,
                "attempts": intent.attempts,
                "unclear": intent.unclear}}

            if _ORDER_ASK.search(query or ""):
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                    out.append(self._trace("order_refuse", text=_ORDER_REFUSAL[:40]))
                    for ev in out:
                        yield ev
                yield {"event": "delta", "data": {"text": _ORDER_REFUSAL}}
                yield {"event": "done", "data": {"degraded": False, "source": "rule",
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            # 能力/来源/隐私/审计这类「问我自己的问题」：口径必须与实现一致，
            # 不能让闲聊模板回一句「你想做什么菜」，也不能去菜谱库里瞎检索。
            meta = (meta_answer(query) if intent.type in (IntentType.CHITCHAT,
                                                         IntentType.KNOWLEDGE_QUERY,
                                                         IntentType.OUT_OF_SCOPE) else None)
            if meta:
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                yield {"event": "delta", "data": {"text": meta}}
                yield {"event": "done", "data": {"degraded": False, "source": "rule",
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            # ---- 目标级分流（config/routing.yaml）：本地生活/店家类直接走联网 ----
            rd = route_decide(resolved)
            if rd.target == "web" and intent.type in (IntentType.CHITCHAT,
                                                      IntentType.OUT_OF_SCOPE):
                intent.type = IntentType.RECIPE_RECOMMEND
                intent.confidence = max(intent.confidence, 0.7)
                intent.source = "route_web"
                intent.unclear = False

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

            # 「这道菜怎么做」但上一轮没提过任何菜：代词没有指代对象，先问清楚，
            # 不能拿历史里不相干的菜或随机推荐冒充。
            if (not changed and _ANAPHORA.search(query) and not intent.entities.dish_name
                    and intent.type in (IntentType.RECIPE_DETAIL, IntentType.RECIPE_RECOMMEND,
                                        IntentType.KNOWLEDGE_QUERY, IntentType.PORTION_CALC)):
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                q = "你说的「这道菜」我这边没对上号，先告诉我是哪道菜？也可以从上一轮推荐的菜里点一道。"
                yield {"event": "clarify", "data": {"question": q, "options": []}}
                yield {"event": "delta", "data": {"text": clarify_answer(q)}}
                yield {"event": "done", "data": {"degraded": False, "clarify": True,
                                                 "unclear": True,
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            # 同名多版本：用户明确说「好几个版本，该看哪个」时让他先选一个，
            # 而不是默默拿 matches[0] 顶上（规格 3.3 的同名陷阱）。
            versions = _version_choices(query)
            if versions and intent.type not in (IntentType.CHITCHAT, IntentType.OUT_OF_SCOPE,
                                                IntentType.PREFERENCE_UPDATE):
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                q = "这几道菜在语料里各有各的做法，你想按哪个来？点一个我就按那个版本讲。"
                opts = [{"label": v, "value": f"{v}怎么做"} for v in versions]
                yield {"event": "clarify", "data": {"question": q, "options": opts}}
                yield {"event": "delta", "data": {"text": clarify_answer(q)}}
                yield {"event": "done", "data": {"degraded": False, "clarify": True,
                                                 "versions": versions,
                                                 "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                return

            if intent.type in (IntentType.CHITCHAT, IntentType.OUT_OF_SCOPE):
                # 这条快速通道也要把已产生的 trace 吐出去：否则线上/评测只看到一句
                # 「超出菜谱范围」，没法判断是 FastText 误判还是复核没生效。
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                text = render_answer(intent, [], query)
                yield {"event": "delta", "data": {"text": text}}
                yield {"event": "done", "data": {"degraded": self._offline}}
                return

            # ---- 长期画像注入检索过滤 ----
            query_exclusions, group_flex = _adjust_group_exclusions(
                query, list(intent.entities.exclusions))
            merged = list(query_exclusions)
            for e in hard_exclusions(profile_items):
                if e not in merged:
                    merged.append(e)
            intent.entities.exclusions = merged
            # 忌口里哪些是「口味偏好」（可因用户明确点名而放宽），哪些是过敏（永不放宽）
            allergy_terms = {str(i.get("value")) for i in profile_items
                             if i.get("kind") == "allergy"
                             and (i.get("status") or "active") == "active"}
            soft_terms = [e for e in hard_exclusions(profile_items) if e not in allergy_terms]
            conflict_note = ""
            if group_flex and out is not None:
                out.append(self._trace("exclusion_adjust", dropped=group_flex,
                                       reason="混合口味聚餐，不当成全桌忌口"))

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

            # ---- 路由：类别推断 + 复杂度 + 通道计划 ----
            # 点名了具体菜就不要再按词表猜类目：「酸梅汤」会被「汤」推成 soup，
            # 再拿这个类目去过滤，恰好把 drink 分类的酸梅汤自己滤掉。
            if intent.entities.dish_name:
                categories = []
            else:
                categories = infer_categories(query) or infer_categories(resolved)
            # 租户标记随过滤器下沉（tenant_mode=off 时恒为 default，不影响单租户）
            filters = apply_tenant(make_filters(intent.entities, categories),
                                   resolve_tenant(uid))
            # DECISION: 用户明确点名某道菜/某个主食材时，「口味类」忌口只作提示、
            # 不再当硬过滤——否则「我想吃鸭肉」会因忌口「蒜」把 4 道鸭菜全滤掉，
            # 表面看就是「本地没有这道菜」，然后静默改走联网。过敏永远不放开。
            relaxed_soft: list[str] = []
            if ((intent.entities.dish_name or intent.entities.ingredients) and soft_terms
                    and intent.type in (IntentType.RECIPE_RECOMMEND, IntentType.MEAL_PLAN)):
                relaxed_soft = list(soft_terms)
                filters = filters.model_copy(update={
                    "exclude_ingredients": [e for e in filters.exclude_ingredients
                                            if e not in soft_terms]})
                if out is not None:
                    out.append(self._trace("preference_relax", terms=soft_terms,
                                           asked=intent.entities.dish_name
                                           or intent.entities.ingredients))
            # 「别再提」：开放推荐时把叫停的词也排除掉；点名菜/指定主食材不拦
            muted_terms = _muted_for_recommend(intent, filters, profile_items, query)
            if muted_terms:
                filters = filters.model_copy(update={
                    "exclude_ingredients": list(dict.fromkeys(
                        list(filters.exclude_ingredients) + muted_terms))})
                if out is not None:
                    out.append(self._trace("mute_exclude", terms=muted_terms))
            plan, c_score, c_why = self._build_plan(intent, resolved, filters)
            if out is not None:
                # 复杂度在 plan 之前已经算完；这里只发一个合并后的路由事件，
                # 不再先发 route 再发 route_detail，避免“路由了两次”的误导。
                out.append(self._trace("route", **plan.to_trace(),
                                       complexity=c_score,
                                       why=c_why or ["常规问题"],
                                       categories=categories))
                out.append(self._trace("route_target", target=rd.target, reason=rd.reason))
            force_web = rd.target == "web"
            use_sql = rd.target == "sql"

            # ---- 模型驱动的工具循环（P0，可 A/B）----
            # mode="agent" 强制走工具循环；mode="workflow" 强制走原链路；
            # 不传时由 AGENT_TOOL_LOOP + 复杂度阈值决定。失败自动回退 workflow。
            if self._should_use_agent(mode, intent, c_score, s):
                if out is not None:
                    for ev in out:
                        yield ev
                    out = []
                try:
                    from ..agentic.tool_agent import run_agent
                    outcome = await run_agent(query, intent, user_id=uid,
                                              session_id=session_id,
                                              avoid_terms=muted_terms)
                except Exception as exc:  # noqa: BLE001
                    log.warning("agent_path_failed", error=str(exc)[:160])
                    outcome = None
                if outcome and outcome.answer:
                    async for ev in self._agent_events(outcome, intent, plan,
                                                       session_id, uid, t_run):
                        yield ev
                    return
                # 模型循环失败：退回 workflow，并留下可归因的 trace
                if out is not None:
                    out.append(self._trace("agent_fallback", reason="agent_failed"))

            retrieval_query = resolved
            sub_questions = list(qp.sub_questions) if qp.complex else []
            decomposed = False
            if sub_questions:
                results, citations = await self._decomposed_retrieval(
                    sub_questions, out, uid, filters,
                    list(intent.entities.exclusions or []),
                    preference_terms=pref_terms)
                decomposed = bool(results)
                verdict = None
                if not decomposed:
                    log.warning("decompose_all_failed", count=len(sub_questions))
                    if out is not None:
                        out.append(self._trace("decompose_fallback",
                                               reason="子问题全部检索失败，退回整句检索"))
                    sub_questions = []
            if not decomposed:
                if (intent.type == IntentType.RECIPE_RECOMMEND and not intent.entities.dish_name
                        and not filters.include_ingredients and not self._offline):
                    hypo = await hyde_expand(query, categories=categories, offline=self._offline)
                    if hypo:
                        retrieval_query = hypo
                        if out is not None:
                            out.append(self._trace("hyde", hypothetical=hypo[:80], used=True))

                # ---- 检索 / 工具调度 ----
                # 上一轮在聊的菜只在这句话还提到它、或是做法/份量追问时才拼进检索词；
                # 「米饭要不要前一晚装好」不该被上一轮的大盘鸡带偏检索。
                ctx_for_search = (ctx_dish if (ctx_dish and (
                    _mentions_dish(query or "", ctx_dish)
                    or intent.type in (IntentType.RECIPE_DETAIL, IntentType.PORTION_CALC)))
                    else None)
                results, citations, verdict = await self._dispatch(
                    intent, retrieval_query, out, uid, filters=filters, plan=plan,
                    rerank_query=resolved, session_id=session_id,
                    context_dish=ctx_for_search, preference_terms=pref_terms)
                if not results and muted_terms:
                    # 排除叫停词后一道都不剩：宁可放宽，也不能因为「别再提」答不上来
                    relaxed_filters = filters.model_copy(update={
                        "exclude_ingredients": [e for e in filters.exclude_ingredients
                                                if e not in muted_terms]})
                    results, citations, verdict = await self._dispatch(
                        intent, retrieval_query, out, uid, filters=relaxed_filters, plan=plan,
                        rerank_query=resolved, session_id=session_id,
                        context_dish=ctx_for_search, preference_terms=pref_terms)
                    if out is not None:
                        out.append(self._trace("mute_relaxed", terms=muted_terms))
                if (not results and soft_terms
                        and (intent.entities.dish_name or intent.entities.ingredients)):
                    # 兜底：明确点名却仍召回为空时再放宽一次口味忌口（过敏不动）
                    retry_filters = filters.model_copy(update={
                        "exclude_ingredients": [e for e in filters.exclude_ingredients
                                                if e not in soft_terms]})
                    results, citations, verdict = await self._dispatch(
                        intent, retrieval_query, out, uid, filters=retry_filters, plan=plan,
                        rerank_query=resolved, session_id=session_id,
                        context_dish=ctx_for_search, preference_terms=pref_terms)
                    if results:
                        relaxed_soft = list(soft_terms)
                if relaxed_soft and results:
                    # 放宽是为了「能看见」本地菜，不是让答案无视忌口：
                    # 优先只保留不含该料的候选，一道都不剩时才按原文给出并提示
                    keep_ids = []
                    for c in self._candidates(results):
                        blob = str(c.get("name") or "") + " " + " ".join(
                            str(x) for x in (c.get("ingredients") or []))
                        if not any(t in blob for t in relaxed_soft):
                            keep_ids.append(c["id"])
                    asked = intent.entities.dish_name or "、".join(intent.entities.ingredients)
                    if keep_ids:
                        results, citations = self._keep(results, citations, set(keep_ids))
                        conflict_note = (
                            "；注意：用户忌口「" + "、".join(relaxed_soft) + "」，"
                            "上面候选已剔除含该料的菜。只用这些菜回答；若用户点名的菜被剔除，"
                            "用一句话说明「原文含该料」，不要改说本地没有。")
                    else:
                        conflict_note = (
                            "；注意：用户本次明确点名「" + str(asked) + "」，但本地原文全部含他的忌口「"
                            + "、".join(relaxed_soft) + "」。必须按原文给做法，"
                            "并用一句话提醒用户这一点、让他自行取舍；不要改说本地没有。")
            # 用户明确点名了菜，先记下来；推荐题的「在聊哪道菜」要等答案生成后再定，
# 因为候选列表的第一位不一定是答案真正推荐的那道（可能被明确否掉）。
            if intent.entities.dish_name and _resolve_dish_ids(intent.entities.dish_name):
                from ..memory.conversation import set_active_dish
                await set_active_dish(session_id, uid, intent.entities.dish_name)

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
            absent = False if decomposed else self._dish_absent(intent, results)
            if absent and out is not None:
                out.append(self._trace("dish_absent", dish=intent.entities.dish_name or "",
                                       candidates=len(self._candidates(results))))
            if (intent.type in _RETRYABLE and not self._offline and not exact_hit
                    and not absent and not force_web and not use_sql and not decomposed):
                results, citations, judge_v, plan = await self._judge_loop(
                    intent, results, citations, out, filters, plan,
                    intent.entities.exclusions, uid=uid, query=resolved,
                    preference_terms=pref_terms)
            elif intent.type in _RETRYABLE and not absent and not force_web and not use_sql \
                    and not decomposed:
                ids = [c["id"] for c in self._candidates(results)]
                if ids:
                    results, citations = self._keep(results, citations, set(ids))
            elif decomposed:
                # 子问题已经各自完成检索和相关性评估；再拿父问题做一次 judge 会把
                # 「配一道汤」这类子结果判成与父问题不相关而整体丢掉。这里保留并集，
                # 由答案生成按子问题逐条汇总。
                ids = [c["id"] for c in self._candidates(results)]
                judge_v = JudgeVerdict("relevant", "judge_uncertain", ids, "accept",
                                       0.7, "子问题检索结果合并", "rule")

            if absent:
                judge_v = JudgeVerdict("irrelevant", "corpus_mismatch", [], "web", 0.4,
                                       f"库里没有「{intent.entities.dish_name}」", "rule")

            # 知识类问题里点名了某道菜（「红烧鸡翅微波炉热多久」）时，即使 judge 认为
            # 原文答不了「热多久」，这道菜的原文仍是可核对证据：答案可以说「原方没写
            # 复热时间，这是原方做法」，也必须点到菜名，不能把整道菜丢掉。
            named = (intent.entities.dish_name
                     if intent.type == IntentType.KNOWLEDGE_QUERY else None)
            # 用户这轮明说了另一道菜时，以新菜为主证据；ctx_dish 只是上一轮的话题，
            # 不能盖过「红烧鸡翅热多久」这种点名问法（否则检索空手而归、连原文都没引）。
            focus_dish = (named if named and _resolve_dish_ids(named) else None) or ctx_dish
            if focus_dish:
                have = {c.get("display_name") if isinstance(c, dict)
                        else getattr(c, "display_name", "") for c in citations}
                if focus_dish not in have:
                    m = _resolve_dish_ids(focus_dish)
                    if m:
                        ctx_extra = await self._call("get_recipe_by_id", out,
                                                     dish_id=m[0]["dish_id"])
                        if ctx_extra.ok:
                            # 放第一位：答案提示词按 results 顺序组织事实，
                            # 正在聊的这道菜必须是主证据，而不是被检索结果挤到后面。
                            results = [ctx_extra] + list(results)
                            citations = list(ctx_extra.citations) + list(citations)

            usable = (judge_v.usable
                      or (not judge_v.usable_ids and judge_v.verdict != "irrelevant")
                      or bool(focus_dish))
            need_web = (not usable) or judge_v.action == "web" or force_web

            # ---- 结构化查询（库存 / 价格 / 做饭历史）：routing.yaml sql_patterns 命中即查表 ----
            sql_res = None
            sql_rows: list = []
            if use_sql:
                sql_res, sql_rows = await self._sql_lookup(query, intent.entities, uid, out)
                if sql_rows:
                    need_web = False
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
            # 但短追问（「剩下的鸡翅能带孩子带饭吗」）只有一件事，judge 被候选带偏
            # 时会把保存/推荐拆成两问；不超过 20 字且没有并列连接词就不采纳反问。
            # 句子里点名的菜在库里有原文时也不反问：主问题能直接答（「皮蛋瘦肉粥能
            # 预约吗」被拆成「先了解做法还是先确认预约」，用户并没有要求二选一）。
            named_known = bool(intent.entities.dish_name
                               and _resolve_dish_ids(intent.entities.dish_name))
            # 已经带硬约束的句子（低油、20 分钟、只有烤箱、孩子不吃辣）不需要
            # 再问「你更看重哪个」：约束就是答案的边界，直接按约束挑。
            constrained = bool(re.search(
                r"(分钟|小时|低油|低脂|减脂|不要|不吃|只有|烤箱|空气炸锅|冰箱|孩子|老人|"
                r"道菜|荤素|冷热|宴|请客|家人|朋友|聚餐)",
                query or ""))
            if (judge_v.action == "clarify" and judge_v.clarify_question
                    and (named_known or constrained or (
                        len(query or "") <= 20
                        and not re.search(r"(还是|或者|另外|顺便|再问)", query or "")))):
                judge_v.action = "accept"
                judge_v.clarify_question = ""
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
                    # 联网用补全后的问句（「这道菜怎么做」→「柱候牛腩 怎么做」），
                    # 但先剥掉「我不吃香菜」这类个人偏好，别拿忌口当搜索词
                    web_q = web_safe_query(resolved)
                    yield {"event": "source",
                           "data": {"source": "web", "phase": "searching",
                                    "note": "本地菜谱库没有可靠结果，正在联网检索…"}}
                    web = await self._call("web_search", out, query=web_q)
                    if out is not None and web.trace:
                        web_err = {} if web.ok else {
                            "error": web.error_type or "empty",
                            "error_message": (web.message or "")[:80],
                        }
                        out.append(self._trace("web_search", **{
                            **web.trace,
                            "adopted": bool(web.ok and web.data),
                            "query_filtered": web_q != resolved,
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
                    elif results and (judge_v.verdict != "irrelevant" or ctx_dish):
                        if out is not None:
                            out.append(self._trace("web_fallback", to="kb",
                                                   error=web.error_type or "empty"))
                    else:
                        give_up = True
                elif results and (judge_v.verdict != "irrelevant" or ctx_dish):
                    source = "kb"
                else:
                    give_up = True

            if sql_res is not None:
                results = list(results) + [sql_res]
            # 严格条件无解时，给「放宽建议」而不是一句“查不到”。主食材/忌口/租户
            # 不参与放宽；时间/厨具/难度/类目只是软条件，放宽后在答案里明确标注。
            if give_up or not results or (intent.type == IntentType.MEAL_PLAN
                                            and _meal_plan_empty(results)):
                relaxed = await self._relaxed_fallback(
                    intent, resolved, filters, plan, out, uid, pref_terms)
                if relaxed:
                    results, citations = relaxed
                    give_up = False
                    source = "kb"
            if relaxed_soft and results:
                # judge / 兜底可能又把含忌口的菜带回来：交付前再按忌口过滤一次，
                # 保证「放宽只是为了看见本地菜」，答案本身仍不推荐冲突菜。
                final_ids = []
                recipes_all = _load_recipes()
                for c in self._candidates(results):
                    rec = recipes_all.get(c["id"]) or {}
                    blob = str(rec.get("display_name") or c.get("name") or "")
                    blob += " " + " ".join(
                        str(i.get("name") or "") for i in (rec.get("ingredients") or []))
                    blob += " " + " ".join(
                        str(s.get("action") or "") for s in (rec.get("steps") or []))
                    if not any(t in blob for t in relaxed_soft):
                        final_ids.append(c["id"])
                if final_ids:
                    results, citations = self._keep(results, citations, set(final_ids))
                    conflict_note = (
                        "；注意：用户忌口「" + "、".join(relaxed_soft) + "」，"
                        "候选已剔除含该料的菜。只用这些菜回答；若点名的菜被剔除，"
                        "用一句话说明「原文含该料」，不要改说本地没有。")
                else:
                    # 本地确实有这道菜的菜谱，但全部与口味忌口冲突：直接说清楚，
                    # 不要一句「本地没有」把用户推去联网。过敏类忌口不走这里（已硬拦）。
                    if out:
                        for ev in out:
                            yield ev
                        out = []
                    dish_names: list[str] = []
                    for c in self._candidates(results):
                        n = str(c.get("name") or "")
                        if n and n not in dish_names:
                            dish_names.append(n)
                    terms = "、".join(relaxed_soft)
                    dish_text = "、".join(dish_names[:4]) or "这几道菜"
                    text = (
                        f"本地菜谱库里有{dish_text}。不过这几道的原文都用 {terms}，"
                        f"和你「不吃{terms}」的忌口冲突，所以我没有直接把它们当推荐给出。"
                        f"想按原文做的话，{terms}可以按自己口味省略；"
                        f"也可以换几道不含{terms}的菜，你说一声我帮你挑。")
                    yield {"event": "citation",
                           "data": {"citations": [c.model_dump() for c in citations],
                                    "source": "kb"}}
                    yield {"event": "delta", "data": {"text": text}}
                    yield {"event": "done",
                           "data": {"degraded": self._offline, "source": "kb",
                                    "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}
                    return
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
            if conflict_note:
                note = conflict_note.lstrip("；")
                profile_text = f"{profile_text}；{note}" if profile_text else note
            # 统一上下文预算：历史/记忆按 app.yaml budget 裁剪，超阈值打标 need_compress
            cb = ContextBudget()
            memory_all = "\n".join(x for x in (summary, profile_text) if x)
            ctx = cb.build(system="", memory=memory_all, history=history,
                           retrieval=[], tool_obs=[])
            keep_mem = cb.memory
            profile_kept = trim_to_tokens(profile_text, max(0, keep_mem // 2))
            summary_kept = trim_to_tokens(
                summary, max(0, keep_mem - estimate_tokens(profile_kept or "")))
            profile_text, summary = profile_kept, summary_kept
            history_text = _history_text(ctx["history"])
            if out is not None:
                out.append(self._trace(
                    "context_budget", used_tokens=ctx["used_tokens"],
                    window_tokens=ctx["window_tokens"],
                    need_compress=ctx["need_compress"],
                    history_turns=len(ctx["history"]),
                    history_dropped=max(0, len(history) - len(ctx["history"])),
                    retrieval_budget=cb.retrieval))
            extract_task = None
            final_verdict: AnswerVerdict | None = None
            # 显式偏好更新已在 _dispatch 里同步落库，这里不再重复抽一遍（省一次 LLM 调用）
            if (get_settings().profile_auto_extract and not self._offline
                    and _PREF_SIGNAL.search(query)
                    and intent.type != IntentType.PREFERENCE_UPDATE):
                extract_task = asyncio.create_task(_extract_and_store(uid, query, session_id))
            general_kb = intent.type in (IntentType.KNOWLEDGE_QUERY, IntentType.INGREDIENT_SUBSTITUTE)
            no_kb_general = general_kb and (give_up or not self._candidates(results))
            if no_kb_general and not self._offline:
                # 库里没有这题的资料，但问的是通用烹饪问题：不联网，也不装作没听懂，
                # 而是先如实说明「库里没有」，再给标注过的常识建议。
                text, mode = await compose(query=query, intent=intent, results=[],
                                           citations=[], history_text=history_text,
                                           summary=summary, profile_text=profile_text,
                                           no_kb=True, retrieval_budget=cb.retrieval)
                if not (text or "").strip():
                    text, mode = give_up_answer(query), "give_up"
                citations = []
            elif give_up:
                text = give_up_answer(query)
                mode = "give_up"
                citations = []
            else:
                g_evidence, g_communities = self._graph_payload(results)
                cur_results, cur_citations, cur_source = results, citations, source

                async def _compose(note: str = "") -> tuple[str, str]:
                    return await compose(
                        query=query, intent=intent, results=cur_results,
                        citations=cur_citations, history_text=history_text,
                        summary=summary, profile_text=profile_text,
                        web=(cur_source == "web"), note=note,
                        graph_evidence=g_evidence, communities=g_communities,
                        retrieval_budget=cb.retrieval,
                        sub_questions=sub_questions or None,
                    )

                text, mode = await _compose()
                # ---- 答案后校验：格式/引用/忌口/联网标注，不合格按反思上限纠正 ----
                checks = self._answer_checks(text, cur_source, intent, query)
                failed = [c for c in checks if not c["passed"]]
                # 确定性答案校验（用量/引用/忌口）和风格检查一起决定要不要反思；
                # 旧实现只看风格检查，用量或引用错误永远进不了这个循环。
                critic_seed = await critic_answer_evaluate_async(
                    text, cur_citations,
                    cited_recipe=self._cited_recipe(text, cur_citations, cur_results),
                    exclusions=intent.entities.exclusions or [],
                    recent_dishes=[str(c.get("name")) for c in
                                   (snapshot or {}).get("candidates") or []][:3],
                    query=query, intent_type=intent.type.value)
                seen_failed = {c["name"] for c in failed}
                for name in critic_seed.failed_checks:
                    if name not in seen_failed:
                        seen_failed.add(name)
                        failed.append({"name": name, "passed": False, "detail": ""})

                # ---- 反思闭环（critic_answer）：rewrite≤1 / expand≤1，累计≤max_actions ----
                # DECISION: 原来这里还有 web 分支，但 critic_answer.evaluate 的动作集合
                # 只有 rewrite/expand/give_up，web 永远不会被返回（死分支）；联网兜底
                # 由 judge 阶段的 critic_retrieval 链路负责，这里直接删掉。
                counters: dict[str, int] = {"rewrite": 0, "expand": 0}
                max_actions = get_settings().reflex_max_actions
                answer_changed = False
                # 第一轮复用刚做过的 critic_seed，避免同一个答案连续调用两次 LLM。
                seed_verdict: AnswerVerdict | None = critic_seed
                while failed and mode == "llm" and not self._offline:
                    if seed_verdict is not None:
                        verdict_ans, seed_verdict = seed_verdict, None
                    else:
                        verdict_ans = await critic_answer_evaluate_async(
                            text, cur_citations,
                            # 用量一致性要拿「答案里真引用到的那道菜」对数，
                            # 不传的话 checks.check_amount_consistency 恒 True（检查形同虚设）
                            cited_recipe=self._cited_recipe(text, cur_citations, cur_results),
                            exclusions=intent.entities.exclusions or [],
                            recent_dishes=[str(c.get("name")) for c in
                                           (snapshot or {}).get("candidates") or []][:3],
                            query=query, intent_type=intent.type.value)
                    action = verdict_ans.action
                    if out is not None:
                        out.append(self._trace(
                            "reflex", action=action, failed=verdict_ans.failed_checks or
                            [c["name"] for c in failed], counters=dict(counters),
                            max_actions=max_actions, llm_checked=verdict_ans.llm_checked))
                    if action == "give_up":
                        text = verdict_ans.give_up_text or give_up_answer(query)
                        mode = "give_up"
                        give_up = True
                        cur_citations = []
                        citations = []
                        break
                    nxt = dict(counters)
                    nxt[action] = nxt.get(action, 0) + 1
                    if action not in ("rewrite", "expand") or \
                            not within_limits(nxt, max_total=max_actions):
                        break
                    counters = nxt
                    old_failed_n = len(failed)
                    if action == "rewrite":
                        retry_text, retry_mode = await _compose(
                            note="上一版没通过校验：" + "、".join(c["detail"] for c in failed) +
                                 "。请严格按规则重写，不要重复这些错误。")
                        checks2 = self._answer_checks(retry_text, cur_source, intent, query)
                        if retry_mode == "llm" and \
                                len([c for c in checks2 if not c["passed"]]) < old_failed_n:
                            text, mode, checks = retry_text, retry_mode, checks2
                            answer_changed = True
                        else:
                            break
                    elif action == "expand":
                        # 只放宽类目这一层软条件；时间/厨具/难度/主食材/忌口都必须保留，
                        # 否则「30 分钟内」「只有微波炉」会在补引用时被悄悄丢掉。
                        soft = filters.model_copy(update={"category": []})
                        dropped = ["category"] if filters.category else []
                        if out is not None:
                            out.append(self._trace("expand_filters", dropped=dropped))
                        exp_results, exp_cits, _ = await self._dispatch(
                            intent, resolved, out, uid, filters=soft, plan=plan,
                            rerank_query=resolved, preference_terms=pref_terms)
                        if not exp_results:
                            break
                        cur_results, cur_citations, cur_source = exp_results, exp_cits, "kb"
                        g_evidence, g_communities = self._graph_payload(cur_results)
                        retry_text, retry_mode = await _compose(
                            note="上一版引用或用量校验没通过，已放宽条件重新检索，请依据新事实重写。")
                        checks2 = self._answer_checks(retry_text, cur_source, intent, query)
                        if retry_mode == "llm" and \
                                len([c for c in checks2 if not c["passed"]]) < old_failed_n:
                            text, mode, checks = retry_text, retry_mode, checks2
                            results, citations, source = cur_results, cur_citations, cur_source
                            answer_changed = True
                        else:
                            cur_results, cur_citations, cur_source = results, citations, source
                            g_evidence, g_communities = self._graph_payload(cur_results)
                            break
                    # （web 分支已删除：critic_answer 只会返回 rewrite/expand/give_up，
                    #   这里曾是一段永远走不到的死代码）
                    failed = [c for c in checks if not c["passed"]]

                # 最终复核：重写后的答案只重新跑了风格检查，critic 的用量/引用/
                # 约束结果还停在旧答案上。这里按「当前真正要交付的文本」再评一次，
                # 并把结果直接交给后面的 critic_answer trace，避免前端两次结论不一致。
                if give_up:
                    final_verdict = None
                    final_failed: list[str] = []
                else:
                    final_verdict = critic_seed
                    if answer_changed:
                        final_verdict = await critic_answer_evaluate_async(
                            text, cur_citations,
                            cited_recipe=self._cited_recipe(text, cur_citations, cur_results),
                            exclusions=intent.entities.exclusions or [],
                            recent_dishes=[str(c.get("name")) for c in
                                           (snapshot or {}).get("candidates") or []][:3],
                            query=query, intent_type=intent.type.value)
                    final_failed = [c["name"] for c in checks if not c["passed"]]
                    for name in (final_verdict.failed_checks if final_verdict else []):
                        if name not in final_failed:
                            final_failed.append(name)

                blocked = False
                if not give_up:
                    text, blocked = _answer_after_reflex(
                        text, final_failed,
                        final_verdict.give_up_text if final_verdict else "",
                        query, offline=self._offline,
                        reflex_mode=get_settings().reflex_mode)
                if blocked:
                    mode = "give_up"
                    give_up = True
                    cur_citations = []
                    citations = []
                    if final_verdict is not None:
                        final_verdict.accepted = False
                        final_verdict.action = "give_up"
                        final_verdict.failed_checks = list(final_failed)
                    if out is not None:
                        out.append(self._trace("reflex_exhausted",
                                               failed=final_failed, delivered=False))

                if out is not None:
                    out.append(self._trace("answer_check",
                                           passed=not final_failed,
                                           failed=final_failed))
                # 答案里先夸的那道菜才是「推荐了它」——按答案正文出现的顺序定
                if snapshot and not give_up:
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
                await save_snapshot(session_id, snapshot, user_id=uid)
                if out is not None:
                    out.append(self._trace("snapshot", candidates=len(snapshot["candidates"]),
                                           recommended=snapshot.get("recommended")))
            if out:
                for ev in out:
                    yield ev
                out = []
            if emit_trace:
                yield self._trace("answer", mode=mode, source=source,
                                  chars=len(text), history_turns=len(history))

            # 以「答案真正推荐/先提到的那道菜」作为下一轮的话题，
            # 候选第一位可能是被明确否掉的菜（「别做蛋炒饭」）。
            # 只在菜品导向的回合更新：知识题的答案会顺带提到库里几道菜
            # （问焯水提到白萝卜丝清汤），拿它当下一轮话题就把用户的菜换掉了。
            if (session_id and source == "kb" and text and not give_up
                    and intent.type in (IntentType.RECIPE_DETAIL, IntentType.PORTION_CALC,
                                        IntentType.RECIPE_RECOMMEND, IntentType.MEAL_PLAN)):
                from ..memory.conversation import set_active_dish
                picked = _first_mentioned(text, self._candidates(results))
                if picked:
                    await set_active_dish(session_id, uid, picked)
            used_citations = filter_used_citations(text, citations)
            yield {"event": "citation",
                   "data": {"citations": [c.model_dump() for c in used_citations],
                            "source": source}}
            yield {"event": "delta", "data": {"text": text}}

            if emit_trace:
                yield await self._critic_answer_trace(intent, text, citations, results, query,
                                                   verdict=final_verdict)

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
            # 出错时也要把已产生的 trace 吐出去，否则事后只看到一个错误码，
            # 无法判断是意图、检索还是工具阶段失败（线上排障的唯一现场）。
            if out is not None:
                for ev in out:
                    yield ev
            yield {"event": "error", "data": exc.to_dict()}
        except Exception:  # noqa: BLE001
            log.exception("orchestrator_unexpected_error")
            # 异常原文只进日志；响应用通用话术，避免连接串/路径等内部信息经 SSE 泄露
            yield {"event": "error", "data": EInternal().to_dict()}

    @staticmethod
    def _should_use_agent(mode: str | None, intent: IntentResult, c_score: int,
                          s) -> bool:
        if intent.type in (IntentType.CHITCHAT, IntentType.OUT_OF_SCOPE,
                           IntentType.PREFERENCE_UPDATE):
            return False
        if s.offline_mode:
            return False
        if mode == "workflow":
            return False
        if mode == "agent":
            return True
        return bool(s.agent_tool_loop and c_score >= s.agent_min_complexity)

    async def _agent_events(self, outcome, intent: IntentResult, plan,
                            session_id: str | None, uid: str, t_run: float):
        """把模型工具循环的 trace / 引用 / 答案转成现有 SSE 事件契约。"""
        for t in outcome.trace:
            span = str(t.get("span") or "agent")
            data = {k: v for k, v in t.items() if k != "span"}
            yield self._trace(span, **data)
        snap = await self._agent_snapshot(outcome, intent, plan)
        if snap:
            await save_snapshot(session_id, snap, user_id=uid)
            yield self._trace("snapshot", candidates=len(snap["candidates"]),
                              recommended=snap.get("recommended"))
        failed = [c["name"] for c in outcome.checks if not c["passed"]]
        yield self._trace("answer_check", passed=not failed, failed=failed)
        yield {"event": "citation",
               "data": {"citations": [c.model_dump() for c in outcome.citations],
                        "source": outcome.source}}
        yield {"event": "delta", "data": {"text": outcome.answer}}
        yield {"event": "done",
               "data": {"degraded": self._offline, "source": outcome.source,
                        "mode": "agent", "steps": outcome.steps,
                        "tool_calls": outcome.tool_calls,
                        "elapsed_ms": int((time.perf_counter() - t_run) * 1000)}}

    async def _agent_snapshot(self, outcome, intent: IntentResult, plan) -> dict | None:
        rows = [c for c in outcome.candidates if c.get("dish_id")]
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
        if ent.exclusions:
            cons.append("不吃" + "、".join(map(str, ent.exclusions)))
        return {"intent": intent.type.value, "source": outcome.source,
                "channels": list(plan.channels), "candidates": rows[:5],
                "constraints": cons,
                "judge": {"verdict": "relevant", "action": "accept",
                          "reasons": ["agent_tool_loop"]},
                "recommended": _first_mentioned(outcome.answer, rows[:5])}

    def _answer_checks(self, text: str, source: str, intent: IntentResult,
                       query: str) -> list[dict]:
        from ..agentic.checks import check_knowledge_answered, style_checks
        results = style_checks(text, web=(source == "web"),
                               exclusions=intent.entities.exclusions or [], query=query)
        ok, detail = check_knowledge_answered(text, query, intent.type.value)
        results.append({"name": "knowledge_answered", "passed": ok, "detail": detail})
        return results

    def _cited_recipe(self, text: str, citations: list,
                      results: list | None = None) -> dict | None:
        """本轮答案实际引用到的那道菜的菜谱原文，供用量一致性检查对数。

        取法：先看引用列表里菜名出现在正文中的那道；没有再退到正文里最先
        「正面提到」的候选菜。都对不上返回 None——checks 会按「无可核对引用」
        放行，保持原有语义（不凭空判死）。
        """
        names = [c.display_name for c in (citations or [])
                 if getattr(c, "display_name", None)]
        if results:
            first = _first_mentioned(text, self._candidates(results))
            if first:
                # 答案正文先提到的才是主菜；水煮牛肉等只是备选，拿它的用料
                # 去核对主菜答案会把「小米椒 30g」误判成用量不一致。
                names = [first] + [n for n in names if n != first]
        for n in names:
            if n and n in (text or ""):
                for rec in _resolve_dish_ids(n):
                    return rec
        return None

    def _build_snapshot(self, intent: IntentResult, results: list, judge_v: JudgeVerdict,
                        source: str, plan: ChannelPlan, exclusions: list[str]) -> dict | None:
        """把这一轮的决策落成快照。候选只留前 5，足够解释又不会把存储撑大。

    位次/分数/通道取自检索结果的 reranked（已按融合重排排好序），名字从 recipes 表补齐，
    保证解释里说的「第几位」就是用户当时看到的顺序。
    """
        reranked: list[dict] = []
        for r in results:
            if isinstance(r, ToolResult):
                trace = r.trace or {}
                if trace.get("reranked"):
                    reranked = list(trace["reranked"])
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
                          exclusions: list[str], *, uid: str = "anon",
                          query: str = "",
                          preference_terms: list[str] | None = None) -> tuple[list, list, JudgeVerdict, ChannelPlan]:
        """准入判定 + 最多两轮纠正。

        返回（过滤后的结果, 引用, 最后一次判定, 最终实际使用的通道计划）。
        DECISION: 只有 action=accept（以及交给外层处理的 clarify/web）才直接定案。
        原先只要 verdict=partial 且 usable_ids 非空就 break，导致 reroute/relax/rewrite
        这些纠正动作根本不会执行——判官说「不够好、换一路试试」却被当成「可以用」。
        """
        reroute_left, relax_left, rewrite_left = 1, 1, 1
        verdict = JudgeVerdict()
        judge_query = self._judge_query(intent, query)

        def keep_usable() -> None:
            nonlocal results, citations
            results, citations = self._keep(results, citations, set(verdict.usable_ids))

        for round_no in range(1, 3):
            cands = self._candidates(results)
            constraints = {"category": filters.category, "exclusions": exclusions,
                           "max_time": filters.max_time_minutes,
                           "tools": filters.tools,
                           "max_difficulty": filters.max_difficulty}
            verdict = await judge(self._judge_query(intent, judge_query), cands,
                                  constraints=constraints,
                                  expected_category=filters.category,
                                  offline=self._offline,
                                  intent_type=intent.type.value)
            if out is not None:
                out.append(self._trace("judge", **verdict.to_trace()))
            verdict = self._guard_verdict(verdict, results, filters, out)
            if verdict.usable and verdict.action in ("accept", "clarify", "web"):
                keep_usable()
                break
            if round_no == 2:
                if verdict.usable:
                    keep_usable()
                else:
                    results, citations = [], []
                break
            action = verdict.action
            if action == "reroute" and reroute_left:
                reroute_left = 0
                new_plan = fallback_plan(plan.channels, verdict.cause,
                                         graph_mode=getattr(plan, "graph_mode", "off"))
                plan = new_plan
                if out is not None:
                    out.append(self._trace("reroute", **new_plan.to_trace()))
                results, citations, _ = await self._dispatch(
                    intent, judge_query, out, uid,
                    filters=filters, plan=new_plan,
                    preference_terms=preference_terms)
            elif action == "relax_filters" and relax_left:
                relax_left = 0
                # 只放宽难度这一项软偏好；时间/厨具/类目/主食材/忌口都保留。
                # 旧实现把时间和厨具也丢掉，会把 150 分钟的菜端给「30 分钟」的用户。
                dropped = ["max_difficulty"] if filters.max_difficulty else []
                soft = filters.model_copy(update={"max_difficulty": None})
                filters = soft
                if out is not None:
                    out.append(self._trace("relax_filters", dropped=dropped))
                results, citations, _ = await self._dispatch(
                    intent, judge_query, out, uid, filters=soft, plan=plan,
                    preference_terms=preference_terms)
            elif action == "rewrite" and rewrite_left:
                rewrite_left = 0
                cands_q = rewrite_query(judge_query)
                if cands_q:
                    if out is not None:
                        out.append(self._trace("rewrite", trigger="judge_query_misparsed",
                                               candidates=cands_q, adopted=cands_q[0]))
                    results, citations, _ = await self._dispatch(
                        intent, cands_q[0], out, uid,
                        # DECISION: 只换检索词，过滤条件原样继承——原先手工 new Filters
                        # 只带了 category/exclude_ingredients，把 tenant_id、
                        # include_ingredients、max_time_minutes、max_difficulty、tools
                        # 全丢了（租户隔离和用户约束一起失效）
                        filters=filters.model_copy(),
                        plan=plan, preference_terms=preference_terms)
                    judge_query = cands_q[0]
            elif action == "decompose":
                subs = decompose(judge_query)
                if subs:
                    if out is not None:
                        out.append(self._trace("decompose", count=len(subs), sub_questions=subs,
                                               adopted=True))
                    picked = subs[:2]
                    # DECISION: decompose 给每个子问题标了 parallel:True，这里原本是
                    # for await 串行，属假并行。改成 gather 真并发：各子问题只写自己的
                    # 返回值，唯一共享写入是 trace 列表 out 的 append（asyncio 单线程下
                    # 原子，只是顺序可能交错，不影响正确性），没有写竞争。
                    # 过滤条件整体继承（含 tenant_id），租户约束不能在分解时丢。
                    gathered = await asyncio.gather(
                        *[self._dispatch(intent, sub["sub"], out, uid,
                                         filters=filters.model_copy(), plan=plan,
                                         preference_terms=preference_terms)
                          for sub in picked],
                        return_exceptions=True)
                    merged_results: list = []
                    merged_citations: list = []
                    for sub, item in zip(picked, gathered, strict=True):
                        if isinstance(item, BaseException):
                            # 单个子问题失败只降级成空结果，不炸掉整轮
                            log.warning("decompose_sub_failed", sub=sub.get("sub"),
                                        error=str(item)[:160])
                            continue
                        r, c, _ = item
                        merged_results.extend(r)
                        merged_citations.extend(c)
                    results, citations = merged_results, merged_citations
            else:
                if verdict.usable:
                    keep_usable()
                else:
                    results, citations = [], []
                break

        # ---- 类目池兜底：语义召不动但库里该类目有一堆可选（「想吃有肉的硬菜」）----
        if not verdict.usable and filters.category and not self._offline:
            pooled = await self._pool_fallback(filters, exclusions, out)
            if pooled is not None:
                results, citations = pooled
                verdict = await judge(
                    self._judge_query(intent, judge_query), self._candidates(results),
                    constraints={"category": filters.category, "exclusions": exclusions,
                                 "max_time": filters.max_time_minutes,
                                 "tools": filters.tools,
                                 "max_difficulty": filters.max_difficulty},
                    expected_category=filters.category, offline=self._offline,
                    intent_type=intent.type.value)
                if out is not None:
                    out.append(self._trace("judge", **verdict.to_trace()))
                verdict = self._guard_verdict(verdict, results, filters, out)
                if verdict.usable:
                    keep_usable()
        return results, citations, verdict, plan

    async def _pool_fallback(self, filters: Filters, exclusions: list[str],
                             out: list[dict] | None):
        """按类目直接从语料池取菜：绕过语义匹配，交给 judge 再判一次。

        「硬菜」这类词在语料里不存在，向量必然召不动，但 meat_dish 类目下有 111 道菜，
        随便挑三道都比「查不到」有用。取不到（类目空池）返回 None，交给联网。
        """
        res = await self._call("pool_recipes", out, categories=filters.category,
                               limit=5, exclude=exclusions,
                               max_time=filters.max_time_minutes,
                               shuffle=True)
        t = res.trace or {}
        if out is not None:
            out.append(self._trace("pool", categories=filters.category,
                                   pool_size=t.get("pool_size", 0),
                                   ok=res.ok, count=len(res.data or []) if res.ok else 0))
        if not res.ok or not res.data:
            return None
        return [res], list(res.citations)

    @staticmethod
    def _judge_query(intent: IntentResult, query: str = "") -> str:
        """给 judge 看的问题：用用户原话（调用方传 resolved），别用 HyDE 假设文本。

        原先只按实体还原，没有实体的推荐/知识问句会被替换成「想吃点合适的菜」，
        judge 根本看不到「微波炉怎么用」「我想吃鸭子」这些关键信息，准入判定失真。
        """
        ent = intent.entities
        q = (query or "").strip()
        if q:
            return q[:200]
        if ent.dish_name:
            return f"{ent.dish_name}怎么做" if intent.type == IntentType.RECIPE_DETAIL else ent.dish_name
        if ent.ingredients:
            return "、".join(ent.ingredients[:3]) + " 能做什么菜"
        return "想吃点合适的菜"

    @staticmethod
    def _build_plan(intent: IntentResult, query: str,
                    filters: Filters) -> tuple[ChannelPlan, int, list[str]]:
        """复杂度先算、通道计划后定；两件事只做一次，trace 也只记一次。"""
        ent = intent.entities
        n_constraints = sum(1 for v in (
            bool(ent.ingredients), bool(ent.exclusions), ent.servings is not None,
            ent.time_limit is not None, bool(ent.flavor)) if v)
        c_score, c_why = complexity(query, conf=intent.confidence,
                                    constraints=n_constraints)
        plan = plan_channels(
            intent.type.value,
            uncertain=bool(intent.confidence < 0.55 or intent.unclear),
            has_dish=bool(ent.dish_name),
            has_ingredients=bool(filters.include_ingredients),
            has_entities=bool(filters.include_ingredients or filters.tools),
            complexity_score=c_score, query=query)
        return plan, c_score, c_why

    async def _critic_answer_trace(self, intent: IntentResult, answer: str, citations: list,
                                   results: list | None = None,
                                   query: str = "",
                                   verdict: AnswerVerdict | None = None) -> dict:
        v = verdict or await critic_answer_evaluate_async(
            answer, citations,
            cited_recipe=self._cited_recipe(answer, citations, results),
            exclusions=intent.entities.exclusions or [],
            query=query, intent_type=intent.type.value)
        return self._trace("critic_answer", accepted=v.accepted, action=v.action,
                           failed_checks=v.failed_checks, llm_checked=v.llm_checked)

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
                                   structured_recall=t.get("structured_recall", 0),
                                   filters_relaxed=t.get("filters_relaxed", False),
                                   filters=t.get("filters", {}),
                                   preference_terms=t.get("preference_terms", []),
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
                    # pipeline 的 global 统计里已有 communities=数量；trace 又要传
                    # 社区摘要列表，同名关键字会 TypeError。先从副本里去掉再展开。
                    glob_stats = {k: v for k, v in glob.items() if k != "communities"}
                    out.append(self._trace("graph_global", **glob_stats,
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

    async def _sql_lookup(self, query: str, ent, uid: str,
                          out: list[dict] | None) -> tuple[ToolResult, list]:
        """库存/价格/做饭历史走预定义 SQL 模板（routing.yaml sql_patterns 命中时调用）。"""
        from ..tools.sql import extract_keyword, pick_template
        tpl = pick_template(query)
        keyword = extract_keyword(query, list(getattr(ent, "ingredients", None) or []))
        res = await self._call("sql_query", out, template=tpl, keyword=keyword,
                               user_id=uid, query=query)
        data = res.data if isinstance(res.data, dict) else {}
        rows = data.get("rows") or []
        if out is not None:
            out.append(self._trace("sql_query", ok=res.ok, template=data.get("template") or tpl,
                                   table=data.get("table"), rows=len(rows),
                                   degraded=bool(data.get("degraded")),
                                   keyword=data.get("keyword") or keyword))
        return res, rows

    async def _call(self, name: str, out: list[dict] | None, **kwargs: Any) -> ToolResult:
        res = await self.tools.call(name, **kwargs)
        if out is not None:
            out.append(self._trace("tool_call", tool=name, ok=res.ok))
        return res

    async def _decomposed_retrieval(self, subs: list[str], out: list[dict] | None,
                                    uid: str, filters: Filters,
                                    exclusions: list[str],
                                    preference_terms: list[str] | None = None
                                    ) -> tuple[list, list[Citation]]:
        """复杂问题：子问题各自定意图/通道后并行检索，逐个准入后合并。

        子问题分类走 `verify=False`，但每个子问题的结果必须再过一次 judge：
        父 judge 会把「配一道汤」判成与父问题不相关，不能沿用；完全不判则会把
        无关菜混进复合答案。这里用「每个子问题自己的 judge」替代父 judge。
        """
        prepared: list[tuple[IntentResult, str, Filters, ChannelPlan]] = []
        for sub in subs:
            try:
                sub_intent = await self.router.route(sub, verify=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("decompose_route_failed", sub=sub[:40], error=str(exc)[:120])
                sub_intent = classify_rule(sub)
            sub_filters = apply_tenant(
                make_filters(sub_intent.entities, infer_categories(sub)),
                resolve_tenant(uid))
            # 父问句里的食材约束只继承给真正提到它的子问题：
            # 「三菜一汤，其中一道要牛肉」→ 含牛肉的子问题带 牛肉 过滤，素菜/汤不带。
            inherited = [
                str(ing) for ing in (filters.include_ingredients or [])
                if has_ingredient([sub], str(ing))
                and not _is_negated_ingredient(sub, str(ing))
                and str(ing) not in (sub_filters.include_ingredients or [])
            ]
            if inherited:
                sub_filters = sub_filters.model_copy(update={
                    "include_ingredients": list(sub_filters.include_ingredients or [])
                    + inherited,
                })
            negated = [
                str(ing) for ing in (filters.include_ingredients or [])
                if _is_negated_ingredient(sub, str(ing))
            ]
            merged_ex = list(dict.fromkeys([
                *(sub_filters.exclude_ingredients or []), *exclusions, *negated,
            ]))
            sub_filters = sub_filters.model_copy(
                update={"exclude_ingredients": merged_ex})
            sub_filters = _inherit_parent_filters(sub_filters, filters)
            sub_plan, _, _ = self._build_plan(sub_intent, sub, sub_filters)
            prepared.append((sub_intent, sub, sub_filters, sub_plan))

        gathered = await asyncio.gather(
            *[self._sub_retrieve(si, sub, f, p, out, uid, preference_terms)
              for si, sub, f, p in prepared],
            return_exceptions=True)
        merged_results: list = []
        merged_citations: list[Citation] = []
        seen_cit: set[tuple[str, str]] = set()
        accepted = rejected = 0
        for (_si, sub, _f, _p), item in zip(prepared, gathered, strict=True):
            if isinstance(item, BaseException):
                log.warning("decompose_sub_failed", sub=sub[:40], error=str(item)[:160])
                continue
            r, c, sub_verdict = item
            if sub_verdict is not None and not sub_verdict.usable:
                rejected += 1
                if out is not None:
                    out.append(self._trace(
                        "decompose_sub_rejected", sub=sub[:80],
                        verdict=sub_verdict.verdict, cause=sub_verdict.cause,
                        action=sub_verdict.action, note=sub_verdict.note[:100]))
                continue
            if not r:
                continue
            accepted += 1
            merged_results.extend(r)
            for cit in c:
                key = (cit.dish_id, cit.source_path)
                if key not in seen_cit:
                    seen_cit.add(key)
                    merged_citations.append(cit)
        if out is not None:
            out.append(self._trace("decompose_merge",
                                   sub_questions=len(prepared),
                                   accepted_subs=accepted, rejected_subs=rejected,
                                   results=len(merged_results),
                                   citations=len(merged_citations)))
        return merged_results, merged_citations

    async def _sub_retrieve(self, intent: IntentResult, sub: str, filters: Filters,
                            plan: ChannelPlan, out: list[dict] | None, uid: str,
                            preference_terms: list[str] | None):
        """单个子问题：检索 → 子 judge → 执行 judge 动作 → 只留认可候选。"""
        results, citations, _ = await self._dispatch(
            intent, sub, out, uid, filters=filters, plan=plan,
            rerank_query=sub, preference_terms=preference_terms)
        if not results:
            return [], [], None
        verdict = await self._judge_sub(intent, sub, filters, results, out)
        if verdict.action == "reroute":
            results, citations, verdict = await self._sub_reroute(
                intent, sub, filters, plan, verdict, out, uid, preference_terms)
        elif verdict.action == "web":
            results, citations, verdict = await self._sub_web(
                sub, filters, results, citations, verdict, out)
        elif verdict.action == "relax_filters" and filters.max_difficulty is not None:
            soft = filters.model_copy(update={"max_difficulty": None})
            if out is not None:
                out.append(self._trace("relax_filters", scope="sub", sub=sub[:80],
                                       dropped=["max_difficulty"]))
            results, citations, _ = await self._dispatch(
                intent, sub, out, uid, filters=soft, plan=plan,
                rerank_query=sub, preference_terms=preference_terms)
            if results:
                verdict = await self._judge_sub(intent, sub, soft, results, out)
        if not verdict.usable:
            return [], [], verdict
        kept_results, kept_citations = self._keep(
            results, citations, set(verdict.usable_ids))
        return self._tag_sub_results(kept_results, sub), kept_citations, verdict

    async def _sub_reroute(self, intent: IntentResult, sub: str, filters: Filters,
                           plan: ChannelPlan, verdict: JudgeVerdict,
                           out: list[dict] | None, uid: str,
                           preference_terms: list[str] | None):
        new_plan = fallback_plan(plan.channels, verdict.cause,
                                 graph_mode=getattr(plan, "graph_mode", "off"))
        if out is not None:
            out.append(self._trace("reroute", scope="sub", sub=sub[:80],
                                   **new_plan.to_trace()))
        results, citations, _ = await self._dispatch(
            intent, sub, out, uid, filters=filters, plan=new_plan,
            rerank_query=sub, preference_terms=preference_terms)
        if not results:
            return [], [], verdict
        verdict = await self._judge_sub(intent, sub, filters, results, out)
        return results, citations, verdict

    async def _sub_web(self, sub: str, filters: Filters, results: list, citations: list,
                       verdict: JudgeVerdict, out: list[dict] | None):
        if not get_settings().web_search_enabled or self._offline:
            if out is not None:
                out.append(self._trace("web_unavailable", scope="sub", sub=sub[:80],
                                       reason="联网未开启或离线模式"))
            return results, citations, verdict
        web_q = web_safe_query(sub)
        web = await self._call("web_search", out, query=web_q)
        if out is not None and web.trace:
            out.append(self._trace("web_search", scope="sub", sub=sub[:80], **{
                **web.trace, "adopted": bool(web.ok and web.data),
                "query_filtered": web_q != sub,
                "error": None if web.ok else (web.error_type or "empty"),
                "reason": f"judge:{verdict.cause}/{verdict.action}",
            }))
        if web.ok and web.data:
            return [web], list(web.citations), JudgeVerdict(
                "relevant", "web_fallback", ["web"], "accept", 0.8,
                "子问题本地候选不足，已联网补充", "web")
        return results, citations, verdict

    async def _relaxed_fallback(self, intent: IntentResult, query: str, filters: Filters,
                                plan: ChannelPlan, out: list[dict] | None, uid: str,
                                preference_terms: list[str] | None):
        """严格过滤为空时的显式放宽：保留主食材/忌口，只放宽软条件并打标。"""
        soft, dropped = _relax_filters(filters)
        if not dropped:
            return None
        results, citations, _ = await self._dispatch(
            intent, query, out, uid, filters=soft, plan=plan,
            rerank_query=query, preference_terms=preference_terms)
        if not results:
            return None
        tagged = []
        for r in results:
            if not isinstance(r, ToolResult):
                continue
            tr = dict(r.trace or {})
            tr.update({"relaxed": True, "relaxed_filters": dropped,
                       "relaxed_note": "没有完全满足原始条件，仅放宽这些软条件"})
            tagged.append(r.model_copy(update={"trace": tr}))
        if out is not None:
            out.append(self._trace("relaxed_fallback", dropped=dropped,
                                   candidates=len(tagged)))
        return tagged, list(citations)

    async def _judge_sub(self, intent: IntentResult, sub: str, filters: Filters,
                         results: list, out: list[dict] | None) -> JudgeVerdict:
        candidates = self._candidates(results)
        if not candidates:
            return JudgeVerdict("irrelevant", "gold_missing", [], "web", 0.8,
                                "子问题没有可用候选", "rule")
        verdict = await judge(
            self._judge_query(intent, sub), candidates,
            constraints={"category": list(filters.category or []),
                         "exclusions": list(filters.exclude_ingredients or []),
                         "max_time": filters.max_time_minutes,
                         "tools": list(filters.tools or []),
                         "max_difficulty": filters.max_difficulty},
            expected_category=filters.category, offline=self._offline,
            intent_type=intent.type.value, timeout_s=12.0)
        if out is not None:
            out.append(self._trace("judge", scope="sub", sub=sub[:80],
                                   **verdict.to_trace()))
        return self._guard_verdict(verdict, results, filters, out)

    @staticmethod
    def _tag_sub_results(results: list, sub: str) -> list:
        tagged: list = []
        for item in results:
            if isinstance(item, ToolResult):
                trace = dict(item.trace or {})
                trace["sub_question"] = sub[:120]
                tagged.append(item.model_copy(update={"trace": trace}))
            else:
                tagged.append(item)
        return tagged

    async def _dispatch(self, intent: IntentResult, query: str,
                        out: list[dict] | None, uid: str = "anon",
                        filters: Filters | None = None, plan: ChannelPlan | None = None,
                        rerank_query: str | None = None,
                        session_id: str | None = None,
                        context_dish: str | None = None,
                        preference_terms: list[str] | None = None):
        ent = intent.entities
        if intent.type == IntentType.RECIPE_DETAIL:
            return await self._detail(intent, query, out, plan=plan,
                                      rerank_query=rerank_query,
                                      preference_terms=preference_terms)
        if intent.type == IntentType.PORTION_CALC:
            return await self._portion(intent, query, out)
        if intent.type == IntentType.INGREDIENT_SUBSTITUTE:
            ing = ent.ingredients[0] if ent.ingredients else query[:6]
            # 「洋葱炒猪肉能不能换成鸡腿肉」：替代表只回答食材层面，答案还需要
            # 这道菜的原文（用料/步骤）才能落地。缺了它，答案会谎称「库里没有这道菜」。
            dish_res = None
            if ent.dish_name:
                m = _resolve_dish_ids(ent.dish_name)
                if m:
                    dish_res = await self._call("get_recipe_by_id", out,
                                                dish_id=m[0]["dish_id"])
                    if not dish_res.ok:
                        dish_res = None
            res = await self._call("list_substitutes", out, ingredient=ing)
            if dish_res is not None:
                return ([dish_res, res], dish_res.citations + res.citations, None)
            # 替代表只给 dish_id+分数、不带引用时，答案没有可核对证据（花菜换来换去
            # 还是花菜）。这种「等于没结果」的情况按类目找可替换的菜。
            if not res.ok or not res.citations:
                cats = infer_categories(query)
                if cats:
                    alt = await self._call("search_recipes", out, query=query, top_k=5,
                                           filters=Filters(category=cats))
                    if alt.ok and alt.data:
                        return [alt], alt.citations, None
            return [res], res.citations, None
        if intent.type == IntentType.PREFERENCE_UPDATE:
            rows = await self._store_explicit_preferences(uid, query, intent, session_id)
            res = ToolResult(ok=True, data={"items": rows},
                             message="偏好已记录" if rows else "偏好没能记录")
            if out is not None:
                out.append(self._trace("preference_write", items=rows))
            return [res], [], None
        if intent.type == IntentType.MEAL_PLAN:
            from ..memory.store import get_session_store
            store = get_session_store()
            saved = (await store.get_state(session_id, "meal_plan", uid=uid)
                     if session_id else None)
            # 「先做哪几道 / 顺序怎么排」是上一轮那张菜单的追问：复用已定的菜，
            # 不能重新按「早餐/午餐/晚餐」配一遍，否则答案里的菜和上一轮对不上。
            if saved and re.search(r"(先做|顺序|时间安排|先煮|先炒|先动|哪几道先)",
                                   query or ""):
                recipes = _load_recipes()
                cits = []
                for p in saved:
                    did = str(p.get("dish_id") or "")
                    rec = recipes.get(did)
                    if rec:
                        cits.append(Citation(dish_id=did,
                                             display_name=rec["display_name"],
                                             source_path=rec.get("source_path") or ""))
                plan_rows = [{"slot": f"s{i}", "goal": p.get("goal") or "",
                              "dish": {k: p.get(k) for k in
                                       ("dish_id", "name", "time_minutes")},
                              "status": "done"} for i, p in enumerate(saved)]
                res = ToolResult(ok=True, citations=cits,
                                 data={"plan": plan_rows, "filled": len(plan_rows),
                                       "total": len(plan_rows), "degraded": False},
                                 trace={"reused_plan": True})
                if out is not None:
                    out.append(self._trace("meal_plan_reuse", dishes=len(plan_rows)))
                return [res], cits, None
            slots = parse_course_slots(query)
            res = await self._call("meal_plan", out, days=1, meals=3,
                                   filters=filters or make_filters(ent),
                                   slots=slots or None, query=query)
            meal_rows = (res.data or {}).get("plan") if isinstance(res.data, dict) else None
            if session_id and meal_rows:
                clean = []
                for p in meal_rows:
                    d = p.get("dish") or {}
                    if not d.get("name"):
                        continue
                    clean.append({"name": d.get("name"), "dish_id": d.get("dish_id"),
                                  "time_minutes": d.get("time_minutes"),
                                  "goal": p.get("goal")})
                if clean:
                    await store.set_state(session_id, "meal_plan", clean, uid=uid)
            return [res], res.citations, None
        # 推荐 / 知识：检索（带通道计划）
        f = filters or make_filters(ent)
        include_kb = intent.type == IntentType.KNOWLEDGE_QUERY
        if include_kb:
            # 知识题句中的「鸡肉/黄瓜」描述的是场景，不是要按用料筛菜谱。
            # 带 include_ingredients 去检索会把 tips 文档全部过滤掉（知识文档没有用料字段），
            # 结果「案板生熟分开」只能召回菜谱，判官判 irrelevant 后变成「查不到」。
            f = f.model_copy(update={"include_ingredients": [], "exclude_ingredients": [],
                                     "category": [], "max_time_minutes": None,
                                     "max_difficulty": None, "tools": []})
        channels = plan.channels if plan else None
        # 话题延续：把「正在聊的菜」拼进检索词与重排词，让该菜的切块排到前面；
        # 原文 query 仍用于生成与判官，避免答案被菜名带偏。
        # 知识题没有菜名可拼时，先把长问句提炼成检索词：ES 中文 match 按字打分，
        # 「黄瓜」两个字会把整排黄瓜菜谱顶上去，真正讲案板生熟的 tips 文档反而出不来。
        rewritten = None
        if include_kb and not ent.dish_name and not context_dish and not self._offline:
            terms = await hyde_terms(query, offline=self._offline)
            if terms:
                rewritten = " ".join(terms)
                if out is not None:
                    out.append(self._trace("rewrite", query=query[:40], terms=terms))
        base_q = rewritten or query
        search_q = f"{context_dish} {base_q}" if context_dish else base_q
        rq = f"{context_dish} {rerank_query or query}" if context_dish else rerank_query
        extra = list(ent.ingredients or [])
        if context_dish and context_dish not in extra:
            extra.append(context_dish)
        res = await self._call("search_recipes", out, query=search_q, filters=f, top_k=8,
                               include_knowledge=include_kb,
                               vegetarian=_is_veg(query, ent.exclusions),
                               channels=channels, rerank_query=rq,
                               graph_mode=(plan.graph_mode if plan else "off"),
                               extra_terms=extra,
                               preference_terms=preference_terms,
                               # 开放推荐每次在合格候选窗口内换样；点名菜/做法题不随机
                               shuffle=(intent.type == IntentType.RECIPE_RECOMMEND
                                        and not ent.dish_name))
        v = self._append_retrieval_trace(search_q, res, out, rerank_query=rq)
        # 正在聊的那道菜的原文必须进证据：追问「要不要放糖」时，检索可能召不回
        # 它，但原文就在库里（糖 0-2g 可选）。少了这一条，答案只能给「查不到」。
        ctx_res = None
        if context_dish:
            matches = _resolve_dish_ids(context_dish)
            if matches:
                ctx_res = await self._call("get_recipe_by_id", out,
                                           dish_id=matches[0]["dish_id"])
        if ctx_res is not None and ctx_res.ok:
            return [ctx_res, res], list(ctx_res.citations) + list(res.citations), v
        return [res], res.citations, v

    async def _store_explicit_preferences(self, uid: str, query: str,
                                          intent: IntentResult,
                                          session_id: str | None) -> list[dict]:
        """用户明确要求「记住」的偏好立即入库（spec 13.4：立即写并确认）。

        优先走 LLM 抽取；离线/抽取失败时用意图里的忌口词兜底。确认话术「记下了」
        必须兑现——只回复不写库会让用户以为已生效，是更糟的缺陷。
        """
        extracted: list[dict] = []
        if not self._offline:
            try:
                extracted = await _extract_and_store(uid, query, session_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("preference_extract_failed", error=str(exc)[:120])
        items = [{"kind": r.get("kind") or "dislike", "value": r.get("value"),
                  "confidence": 0.9}
                 for r in extracted if r.get("value")]
        if not items:
            words = list(intent.entities.exclusions or [])
            m = re.search(r"(?:对|吃|喝了?)([一-龥]{1,6}?)过敏", query)
            if m:
                words.append(m.group(1))
            kind = "allergy" if "过敏" in query else "dislike"
            items = [{"kind": kind, "value": w, "confidence": 0.9} for w in words[:6]]
        if not items:
            return []
        rows = await get_profile_store().upsert_items(
            uid, items, source=session_id or "chat", evidence=query[:160],
            origin="manual", status="active")
        return [{"kind": r.get("kind"), "value": r.get("value")} for r in rows]

    async def _detail(self, intent: IntentResult, query: str, out: list[dict] | None,
                      plan: ChannelPlan | None = None, rerank_query: str | None = None,
                      preference_terms: list[str] | None = None):
        matches = _resolve_dish_ids(intent.entities.dish_name)
        if matches:
            res = await self._call("get_recipe_by_id", out, dish_id=matches[0]["dish_id"])
            # DECISION: 多版本提示原来是个裸 dict，会被 _keep/build_user_prompt 按
            # 「不是 ToolResult」丢掉；放 trace 不放 data，避免 matches 列表被拼进
            # LLM 提示词（answer.build_user_prompt 会把 dict 型 data 当事实收进去）。
            note = ToolResult(ok=True, trace={"matches": matches})
            # 防溅/防烫这类安全问法，光有菜谱不够（原文通常只写做法，不写安全提示）。
            # 顺手把知识文档一起作为证据（《学习炒与煎》写明「水导致热油飞溅」），
            # 答案才有可核对的安全依据，而不是全靠「原文没写」的经验话。
            extra: list[ToolResult] = []
            if _VERSION_ASK.search(query or ""):
                # 「选哪个版本油少一点」：只给当前版本时答案会谎称「库里就一个版本」。
                # 同一后缀的兄弟版本（红烧肉四版）一起取来，才能按油量/时间对照。
                root = matches[0]["display_name"][-3:]
                siblings = [r for r in _load_recipes().values()
                            if is_dish(r) and r["display_name"].endswith(root)
                            and r["dish_id"] != matches[0]["dish_id"]][:4]
                for s in siblings:
                    d = await self._call("get_recipe_by_id", out, dish_id=s["dish_id"])
                    if d.ok:
                        extra.append(d)
            if _SAFETY.search(query or ""):
                k = await self._call("search_recipes", out, query=query, top_k=3,
                                     include_knowledge=True, filters=Filters())
                if k.ok and k.data:
                    extra.append(k)
            return ([res, note] + extra,
                    res.citations + sum((k.citations for k in extra), []),
                    RetrievalVerdict(True, "accept", ["exact_dish_match"]))
        # 精确菜名未命中时（同义/口语，如「番茄炒鸡蛋」vs「西红柿炒鸡蛋」）走语义检索取最相关一道
        res = await self._call("search_recipes", out, query=query, top_k=1,
                               channels=plan.channels if plan else None,
                               rerank_query=rerank_query,
                               preference_terms=preference_terms,
                               graph_mode=("local" if plan and plan.graph_mode != "off" else "off"))
        v = self._append_retrieval_trace(query, res, out, rerank_query=rerank_query)
        if res.data:
            det = await self._call("get_recipe_by_id", out, dish_id=res.data[0]["dish_id"])
            return [det], det.citations, v
        # 未命中：ok=False 的 ToolResult（message 直接给渲染层），不再塞裸 dict
        return [ToolResult(ok=False, error_type="E_NOT_FOUND",
                           message="未找到该菜", suggest="换个菜名或同义说法试试")], \
            [], v or RetrievalVerdict(False, "expand", ["empty_hits"])

    async def _portion(self, intent: IntentResult, query: str, out: list[dict] | None):
        if intent.entities.servings is None:
            return [ToolResult(ok=False, error_type="E_INVALID",
                               message="需要菜名和人数才能换算")], [], None
        matches = _resolve_dish_ids(intent.entities.dish_name)
        if matches:
            dish_id = matches[0]["dish_id"]
        else:
            res = await self._call("search_recipes", out, query=query, top_k=1)
            self._append_retrieval_trace(query, res, out)
            if not res.data:
                return [ToolResult(ok=False, error_type="E_NOT_FOUND",
                                   message="未找到该菜")], [], None
            dish_id = res.data[0]["dish_id"]
        det = await self._call("get_recipe_by_id", out, dish_id=dish_id)
        cal = await self._call("calc_portion", out, dish_id=dish_id,
                               servings=intent.entities.servings)
        return [det, cal], det.citations, None


def _relax_filters(filters: Filters) -> tuple[Filters, list[str]]:
    """无解兜底只放宽软条件；主食材、忌口和租户隔离必须保留。"""
    update: dict = {}
    dropped: list[str] = []
    if filters.max_time_minutes is not None:
        update["max_time_minutes"] = None
        dropped.append("max_time_minutes")
    if filters.tools:
        update["tools"] = []
        dropped.append("tools")
    if filters.max_difficulty is not None:
        update["max_difficulty"] = None
        dropped.append("max_difficulty")
    if filters.category:
        update["category"] = []
        dropped.append("category")
    return filters.model_copy(update=update), dropped


def _meal_plan_empty(results: list) -> bool:
    """配餐工具返回了结构但一个槽位都没填上。"""
    if not results:
        return True
    for r in results:
        if isinstance(r, ToolResult) and isinstance(r.data, dict) and "filled" in r.data:
            return int(r.data.get("filled") or 0) == 0
    return False


def _adjust_group_exclusions(query: str, exclusions: list[str]) -> tuple[list[str], list[str]]:
    """混合口味聚餐：「有人不吃辣、有人无辣不欢」不能把辣当成全桌忌口。"""
    mixed_spicy = (re.search(r"有人.{0,8}不吃(?:辣|麻辣)", query or "")
                   and re.search(r"(?:无辣不欢|爱吃辣|喜欢吃辣|要辣)", query or ""))
    if not mixed_spicy:
        return list(exclusions), []
    kept = [e for e in exclusions if e not in ("辣", "麻辣")]
    dropped = [e for e in exclusions if e in ("辣", "麻辣")]
    return kept, dropped


def _is_negated_ingredient(text: str, ingredient: str) -> bool:
    """「非牛肉 / 不要牛肉 / 牛肉除外」不能再继承父问句的牛肉过滤。"""
    if not ingredient:
        return False
    ing = re.escape(ingredient)
    return bool(re.search(
        rf"(?:非|不含|不要|不吃|没有|无)\s*{ing}|{ing}\s*(?:以外|之外|除外)", text or ""))


def _inherit_parent_filters(sub: Filters, parent: Filters) -> Filters:
    """把父问句的硬约束继承到子问题；食材约束单独按子问题是否提到来继承。

    - 时间/难度取更严格值；厨具以父问句为准（「家里只有微波炉」是全局条件）；
    - 类目不继承：父问句的类目常是从「三菜一汤」推出来的大类，
      套到「牛肉 / 素菜 / 汤」每个子问题上会把别的槽位全部滤空。
    """
    update: dict = {}
    if parent.max_time_minutes:
        current = sub.max_time_minutes
        update["max_time_minutes"] = parent.max_time_minutes if current is None \
            else min(current, parent.max_time_minutes)
    if parent.max_difficulty:
        current = sub.max_difficulty
        update["max_difficulty"] = parent.max_difficulty if current is None \
            else min(current, parent.max_difficulty)
    if parent.tools:
        update["tools"] = list(dict.fromkeys(parent.tools))
    return sub.model_copy(update=update) if update else sub


# 会直接影响答案正确性/安全的失败项；格式类（如编号）不阻断交付，只留 trace。
_HARD_ANSWER_FAILURES = frozenset({
    "constraints", "safety", "answer_relevance", "amount_consistency",
    "citations_complete", "knowledge_answered", "no_leak", "web_label",
    "health_hint", "substance",
})


def _answer_after_reflex(text: str, failed: list[str], give_up_text: str,
                         query: str, *, offline: bool, reflex_mode: str) -> tuple[str, bool]:
    """最终答案仍有硬性未通过项时，不再把未过检答案交给用户。

    offline 模式是模板兜底，reflex=off 是用户明确关闭校验；这两种情况保留原文。
    编号等格式项只留 trace，不因为格式误报把完整答案换成兜底文案。
    """
    hard_failed = [name for name in failed if name in _HARD_ANSWER_FAILURES]
    if not hard_failed or offline or reflex_mode == "off":
        return text, False
    return give_up_text.strip() or give_up_answer(query), True


def _history_text(history: list[dict]) -> str:
    """把 ContextBudget 已裁好的历史渲染成文本（条数/长度由预算决定，不再固定 6×120）。"""
    if not history:
        return ""
    lines = []
    for m in history:
        role = "用户" if m.get("role") == "user" else "助手"
        text = (m.get("content") or "").strip().replace("\n", " ")
        if text:
            lines.append(f"{role}：{text[:180]}")
    return "\n".join(lines)


def _muted_for_recommend(intent: IntentResult, filters: Filters,
                         profile_items: list[dict] | None, query: str = "") -> list[str]:
    """「别再提」在推荐路径生效；点名菜/指定主食材/用户这轮明说要它时不拦。"""
    if intent.type not in (IntentType.RECIPE_RECOMMEND, IntentType.MEAL_PLAN):
        return []
    if intent.entities.dish_name:
        return []
    if filters.include_ingredients:
        return []
    said = re.sub(r"\s+", "", query or "")
    out: list[str] = []
    for it in profile_items or []:
        if it.get("status") != "muted" or mute_expired(it):
            continue
        term = str(it.get("norm") or it.get("value") or "")
        # 用户这句里自己提到了它（「我想吃鸭肉」）→ 这是显式请求，不叫停
        if said and any(v and v in said for v in mute_variants(term)):
            continue
        for variant in mute_variants(term):
            if variant and variant not in out:
                out.append(variant)
    return out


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
    # 「别再提」= 词级黑名单：叫停过的词不再从新对话里被收成候选
    muted = await get_profile_store().muted_terms(user_id)
    for kind in ("dislike", "allergy", "like", "diet", "cuisine"):
        for v in (data.get(kind) or [])[:6]:
            value = str(v or "").strip()
            if not value or not valid_candidate(kind, value) or blocked_by_mute(value, muted):
                continue
            items.append({
                "kind": kind,
                "value": value,
                "confidence": 0.8,
                "evidence": query[:160],
                # DECISION: 过敏越级生效（安全优先），其余等用户点头。原先整批按
                # 「这一句里含过敏」一刀切成 active，会顺带把同句里的喜好也变成硬生效。
                "status": "active" if kind == "allergy" else "pending",
            })
    if not items:
        return []
    rows = await get_profile_store().upsert_items(
        user_id, items, source=(session_id or "chat"), evidence=query[:160],
        # 从对话里现抽的东西一律进「猜猜是什么」，等用户在页面上确认后才真正参与过滤
        origin="inferred", status="pending",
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
