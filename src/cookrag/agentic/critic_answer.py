"""生成评估 critic（规格 11.5 / T20）：确定性检查 + 动作上限，give_up 话术含三要素。

三种模式：
- off：跳过评估，直接 accept；
- light：只跑确定性检查（用量/引用/忌口/安全）；
- full：确定性检查 + 快模型相关性检查（超时/不可用按不阻断处理）。
动作上限：rewrite≤1 / expand≤1 / web≤1，累计 ≤3；评估超时按 accept 继续。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common.models import Citation
from ..settings import get_settings
from .checks import run_all

MAX_REWRITE = 1
MAX_EXPAND = 1
MAX_WEB = 1
MAX_TOTAL = 3


@dataclass
class AnswerVerdict:
    accepted: bool
    action: str  # accept | rewrite | expand | web | give_up
    failed_checks: list[str] = field(default_factory=list)
    give_up_text: str = ""
    llm_checked: bool = False


def _give_up_text(recent_dishes: list[str]) -> str:
    dishes = "、".join(recent_dishes[:3]) if recent_dishes else "暂未找到合适菜谱"
    return (f"这条我没把握，建议照菜谱原文核对。已尝试检索与校验仍未通过，"
            f"可试试这些最近的菜：{dishes}。")


def _verdict(answer: str, citations: list[Citation], failed: list[str],
             cited_recipe: dict | None, exclusions: list[str] | None,
             recent_dishes: list[str] | None, *, llm_checked: bool = False) -> AnswerVerdict:
    if not failed:
        return AnswerVerdict(True, "accept", llm_checked=llm_checked)
    # 按代价从低到高：约束/安全问题回改写，用量/引用问题回检索；
    # LLM 相关性检查失败也回改写——检索没错，是答案没回应用户。
    if any(f in ("constraints", "safety", "answer_relevance") for f in failed):
        action = "rewrite"
    elif any(f in ("amount_consistency", "citations_complete") for f in failed):
        action = "expand"
    else:
        action = "give_up"
    return AnswerVerdict(False, action, failed,
                         _give_up_text(recent_dishes or []),
                         llm_checked=llm_checked)


def evaluate(answer: str, citations: list[Citation],
             cited_recipe: dict | None = None,
             exclusions: list[str] | None = None,
             recent_dishes: list[str] | None = None) -> AnswerVerdict:
    """确定性检查版（light/off）；full 档由 evaluate_async 追加 LLM 检查。"""
    mode = get_settings().reflex_mode
    if mode == "off":
        return AnswerVerdict(True, "accept")
    results = run_all(answer, citations, cited_recipe, exclusions)
    failed = [r["name"] for r in results if not r["passed"]]
    return _verdict(answer, citations, failed, cited_recipe, exclusions,
                    recent_dishes)


async def evaluate_async(answer: str, citations: list[Citation],
                         cited_recipe: dict | None = None,
                         exclusions: list[str] | None = None,
                         recent_dishes: list[str] | None = None,
                         *, query: str = "", intent_type: str = "") -> AnswerVerdict:
    """按 reflex.mode 执行：off 跳过；light 只跑确定性检查；full 再加 LLM 相关性。"""
    mode = get_settings().reflex_mode
    if mode == "off":
        return AnswerVerdict(True, "accept")
    results = run_all(answer, citations, cited_recipe, exclusions)
    failed = [r["name"] for r in results if not r["passed"]]
    llm_checked = False
    # full 档：确定性检查之外，再让快模型判断「答案有没有直接回应问题」。
    # 模型超时/不可用时 rel=None，按「不阻断」处理，不把基础设施故障算成答案错误。
    if mode == "full" and query:
        rel = await answer_relevance(query, answer, intent_type)
        if rel is not None:
            llm_checked = True
            if not rel[0] and "answer_relevance" not in failed:
                failed.append("answer_relevance")
    return _verdict(answer, citations, failed, cited_recipe, exclusions,
                    recent_dishes, llm_checked=llm_checked)


def within_limits(counters: dict[str, int], *, max_total: int | None = None) -> bool:
    """反思动作上限：单类动作各 ≤1、累计 ≤ app.yaml reflex.max_actions。"""
    total_cap = MAX_TOTAL if max_total is None else max_total
    return (counters.get("rewrite", 0) <= MAX_REWRITE
            and counters.get("expand", 0) <= MAX_EXPAND
            and counters.get("web", 0) <= MAX_WEB
            and sum(counters.values()) <= total_cap)


_REL_SYSTEM = (
    "你是答案相关性审核员。判断答案是否直接回应了用户的问题，而不是答非所问、"
    "只推荐菜、或只给无关的通用建议。只输出 JSON："
    '{"relevant": true 或 false, "reason": "一句话说明"}'
)


async def answer_relevance(query: str, answer: str, intent_type: str = "",
                           *, timeout: float | None = None) -> tuple[bool, str] | None:
    """fast 模型语义相关性检查。

    返回 (是否相关, 原因)；模型不可用 / 超时 / 解析失败时返回 None，调用方按「不阻断」处理。
    只在 LLM 生成模式下调用，避免上游超时时再叠加一次等待。
    """
    if not answer or len(answer.strip()) < 10:
        return None
    settings = get_settings()
    if timeout is None:
        timeout = settings.critic_timeout_s
    if settings.offline_mode or not settings.llm_configured:
        return None
    try:
        import asyncio
        import json
        import re

        from ..llm.client import get_llm

        user = (f"用户问题：{query}\n意图：{intent_type or 'unknown'}\n"
                f"答案：{answer[:1400]}")
        raw = await asyncio.wait_for(
            get_llm().generate(_REL_SYSTEM, user, temperature=0.0, fast=True),
            timeout=timeout)
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            return None
        data = json.loads(m.group(0))
        return bool(data.get("relevant")), str(data.get("reason") or "")[:140]
    except Exception:  # noqa: BLE001
        return None
