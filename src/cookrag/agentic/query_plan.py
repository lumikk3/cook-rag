"""查询理解（LLM）：判断清晰度、按上下文改写、识别复杂问题并拆子问题。

与旧版 `rewrite.py` 的区别：
- 只有 LLM 判定「表述模糊」才改写；清晰的问句原样使用，不再因为出现「推荐」就
  强行补「怎么做」；
- 改写必须结合会话记忆/长期偏好，补全省略与指代，不新增用户没说的约束；
- 复杂问题由 LLM 拆成 2–4 个自足子问题，交给编排器并行检索后汇总作答。

离线或模型不可用时退回规则：只识别「三菜一汤/一日三餐」这类结构，不做改写。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..common.logging import get_logger
from ..settings import get_settings
from .decompose import decompose, should_decompose

log = get_logger("query_plan")

_MAX_REWRITE_CHARS = 120
_JSON = re.compile(r"\{.*\}", re.S)
# 指代/多目标连接词：出现时必须让 LLM 结合记忆判断，不能走规则快路径
_ANAPHORA = re.compile(r"(这|那|它|上面|刚才|之前|哪个|哪一个)")
_COMPLEX = re.compile(r"(还是|或者|另外|顺便|再问)")

SYSTEM = """你是菜谱助手的查询理解器，只做三件事，不要回答做菜问题本身。

1. 判断 clear：用户这句话是否已经表达清楚、可以直接拿去检索？
2. 如果 clear=false，生成 rewritten：结合最近对话和长期偏好，把省略、指代、
   上下文中才成立的信息补全成一句可独立检索的话。要求：
   - 保持用户原意和意图，不得把「想吃什么/推荐」改写成「怎么做」；
   - 不得新增用户没说的食材、忌口、时间、厨具等约束；
   - 补全后仍无法确定时，rewritten 返回 null，交给后续反问。
3. 判断 complex：这句话是否包含多个必须分别检索/分别回答的独立目标？
   只有确实需要拆开并行处理时才设为 true，并给出 2–4 个自足子问题。
   单个问题即使很长、约束很多，也不算复杂。

只输出 JSON：
{"clear":true,"rewritten":null,"complex":false,"sub_questions":[],"reason":"一句话"}
sub_questions 是字符串数组；不复杂时为空数组。"""


@dataclass
class QueryPlan:
    clear: bool = True
    rewritten: str | None = None
    complex: bool = False
    sub_questions: list[str] = field(default_factory=list)
    reason: str = ""
    source: str = "rule"

    def to_trace(self) -> dict:
        return {
            "clear": self.clear,
            "rewritten": self.rewritten,
            "complex": self.complex,
            "sub_questions": self.sub_questions,
            "reason": self.reason[:160],
            "source": self.source,
        }


def _cfg() -> dict:
    return dict(get_settings().app_cfg.get("query_plan") or {})


def rule_plan(query: str, *, reason: str = "") -> QueryPlan:
    """离线/失败兜底：只做结构分解，不擅自改写用户原话。"""
    subs = [str(s.get("sub") or "") for s in decompose(query)] if should_decompose(query) else []
    subs = [s for s in subs if s]
    # 规则分解原本只给「荤/素/半荤/汤」槽位，会丢掉问句里的食材和点名菜；
    # 模型不可用时至少把这两类硬信息补回一个槽位。
    try:
        from ..intent.classifier import classify_rule

        ent = classify_rule(query).entities
        if subs and ent.ingredients:
            subs[0] = f"推荐一道含{ent.ingredients[0]}的荤菜"
        m = re.search(r"(?:另外|还有|顺便)?(?:再)?(?:告诉我|问一下|想问|教我)?"
                      r"([一-龥]{2,8})怎么做", query)
        if m:
            question = f"{m.group(1)}怎么做"
            if question not in subs:
                if len(subs) >= 4:
                    subs[-1] = question
                else:
                    subs.append(question)
    except Exception:  # noqa: BLE001
        pass
    return QueryPlan(clear=True, rewritten=None, complex=len(subs) >= 2,
                     sub_questions=subs[:4],
                     reason=reason or ("规则识别到多目标结构" if subs else "规则兜底，不改写"),
                     source="rule")


def parse_plan(raw: str, *, query: str, resolved: str = "", max_sub: int = 4) -> QueryPlan | None:
    """解析 LLM JSON；字段不合法时返回 None，由调用方走规则兜底。"""
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    clear = bool(data.get("clear", True))
    rewritten = data.get("rewritten")
    rewritten = str(rewritten).strip() if rewritten else None
    if rewritten and (rewritten == (resolved or query).strip() or len(rewritten) > _MAX_REWRITE_CHARS):
        rewritten = None
    if clear:
        rewritten = None

    raw_subs = data.get("sub_questions") or []
    subs: list[str] = []
    if isinstance(raw_subs, list):
        for item in raw_subs:
            if isinstance(item, dict):
                item = item.get("sub") or item.get("question") or item.get("text")
            text = str(item or "").strip()
            if len(text) >= 2 and text not in subs:
                subs.append(text)
    complex_ = bool(data.get("complex", False)) and len(subs) >= 2
    if not complex_:
        subs = []

    return QueryPlan(
        clear=clear,
        rewritten=rewritten,
        complex=complex_,
        sub_questions=subs[: max(2, max_sub)],
        reason=str(data.get("reason") or "")[:160],
        source="llm",
    )


def _rule_fast_path(query: str) -> QueryPlan | None:
    """实体/结构已经明确的短问句直接走规则，省掉 3-6s 的 QueryPlan LLM。"""
    q = (query or "").strip()
    if not q or len(q) > 40 or _ANAPHORA.search(q) or _COMPLEX.search(q):
        return None
    from ..intent.classifier import classify_rule

    result = classify_rule(q)
    ent = result.entities
    if (ent.dish_name or ent.ingredients or ent.exclusions
            or ent.time_limit is not None or ent.servings is not None):
        return rule_plan(q, reason="规则快路径：实体明确")
    if should_decompose(q):
        return rule_plan(q, reason="规则快路径：结构可拆")
    if len(q) <= 30 and result.type.value in ("knowledge_query", "recipe_detail"):
        return rule_plan(q, reason="规则快路径：明确做法/知识问句")
    return None


async def plan_query(query: str, *, resolved: str = "", history_text: str = "",
                     summary: str = "", profile_text: str = "",
                     offline: bool = False) -> QueryPlan:
    """LLM 查询理解；任何失败都退回规则，不阻断主链路。"""
    cfg = _cfg()
    if not cfg.get("enabled", True) or offline:
        return rule_plan(query)
    if len((query or "").strip()) < 2:
        return rule_plan(query, reason="问题过短，不需要判断")
    if cfg.get("fast_path", True):
        fast = _rule_fast_path(query)
        if fast is not None:
            return fast

    max_sub = int(cfg.get("max_sub_questions", 4))
    user = (
        f"最近对话：\n{(history_text or '（无）')[:1200]}\n\n"
        f"长期偏好：\n{(profile_text or '（无）')[:800]}\n\n"
        f"本轮问题：{query}\n"
        f"指代消解后：{resolved or query}\n"
        f"（对话摘要：{(summary or '（无）')[:400]}）"
    )
    timeout_s = float(cfg.get("timeout_s", 8.0))
    try:
        from ..llm.client import get_llm

        raw = await get_llm().generate(
            SYSTEM, user, fast=True, temperature=0.0, timeout_s=timeout_s,
            max_tokens=int(cfg.get("max_tokens", 500)))
    except Exception as exc:  # noqa: BLE001
        log.warning("query_plan_failed", error=str(exc)[:120])
        return rule_plan(query, reason=f"模型不可用：{type(exc).__name__}")
    parsed = parse_plan(raw, query=query, resolved=resolved, max_sub=max_sub)
    if parsed is None:
        return rule_plan(query, reason="模型输出无法解析")
    return parsed
