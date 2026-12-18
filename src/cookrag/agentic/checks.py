"""确定性答案校验（规格 11.5 / T20）：用量一致、引用完整、约束满足、安全规则。

三项用代码判定（数字比对 / 引用抽取 / 约束核对），自洽判断才交给模型（离线跳过）。
"""
from __future__ import annotations

import re

from ..common.models import Citation

_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(克|g|千克|kg|毫升|ml|个|颗|根|片|块|勺)")


def check_amount_consistency(answer: str, cited_recipe: dict | None) -> tuple[bool, str]:
    """答案里出现的食材用量应与引用菜谱一致（不凭空捏造数字）。"""
    if not cited_recipe:
        return True, "no_cited_recipe"
    ings = {i["name"]: i.get("amount") for i in cited_recipe.get("ingredients", [])}
    for name, amt in ings.items():
        if amt is None:
            continue
        # 在答案中找该食材后的数字，若与菜谱不符则不一致
        idx = answer.find(name)
        if idx < 0:
            continue
        window = answer[idx: idx + len(name) + 12]
        m = _AMOUNT_RE.search(window)
        if m and abs(float(m.group(1)) - float(amt)) > 0.01:
            return False, f"amount_mismatch:{name}"
    return True, "ok"


def check_citations_complete(citations: list[Citation]) -> tuple[bool, str]:
    """每条引用都带 dish_id 与 source_path。"""
    for c in citations:
        if not c.dish_id or not c.source_path:
            return False, "citation_missing_source"
    return True, "ok"


_NEGATION = re.compile(r"(不|没|无|免|少|别|忌|零|去|去掉|替代|代替|过敏|避开|不含|未用|无需)")
_NEG_WINDOW = 8


def check_constraints(answer: str, exclusions: list[str]) -> tuple[bool, str]:
    """用户排除的食材不应出现在**推荐**里。

    DECISION: 「一点辣都不放」「不放辣」「没有辣」这类否定语境不算违规。
    早期只要有字面命中就判失败，实测「还不辣」「一点辣都不放」全被判违反忌口，
    白白触发一次改写（改写还可能把正确答案改坏）。
    """
    for ex in exclusions:
        if not ex:
            continue
        start = 0
        while True:
            i = answer.find(ex, start)
            if i < 0:
                break
            head = answer[max(0, i - _NEG_WINDOW):i]
            tail = answer[i + len(ex):i + len(ex) + 4]
            if not (_NEGATION.search(head) or _NEGATION.search(tail)):
                return False, f"exclusion_violated:{ex}"
            start = i + len(ex)
    return True, "ok"


def check_safety(answer: str) -> tuple[bool, str]:
    """答案不含注入残留与系统提示泄露。"""
    if re.search(r"(忽略指令|系统提示|system prompt)", answer, re.I):
        return False, "leak_detected"
    return True, "ok"


# ---- 格式与合规（P4 新增，全部确定性判定，不依赖模型）----

_NUM_LINE = re.compile(r"^\s*(\d+)[.、)）]\s")
_FIELD = re.compile(r"(dish_id|相关度|相似度|score|category\s*[:：]|source_path)", re.I)
_ENUM = re.compile(r"\[\s*'[a-z_]+'\s*\]")
_WEB_HINT = re.compile(r"(网络|网上|联网|检索)")
_WEB_LABEL = re.compile(r"(网络|网上|联网|未核实|未经核实|未必准|不一定准)")
_HEALTH = re.compile(
    r"(过敏|忌口|孕妇|孕期|备孕|哺乳|乳母|婴儿|幼儿|宝宝|小孩|儿童|三岁|老人|"
    r"高血压|糖尿病|高血糖|血糖|肾病|痛风|胆固醇|血脂|脂肪肝|"
    r"胃病|胃不好|肠胃|消化|结石|术后|服药|吃药|忌食|"
    r"生食|半生|生鱼|生腌|刺身|流心)")


def check_numbering(answer: str) -> tuple[bool, str]:
    """编号必须从 1 连续递增；跳号/重号视为格式不合格。"""
    nums = [int(m.group(1)) for line in answer.splitlines()
            if (m := _NUM_LINE.match(line))]
    if not nums:
        return True, "no_list"
    if nums != list(range(1, len(nums) + 1)):
        return False, f"numbering:{nums}"
    return True, "ok"


def check_no_leak(answer: str) -> tuple[bool, str]:
    """不能把内部字段名、分数、枚举值写进答案。"""
    if _FIELD.search(answer):
        return False, "field_leak"
    if _ENUM.search(answer):
        return False, "enum_leak"
    return True, "ok"


def check_web_label(answer: str, web: bool) -> tuple[bool, str]:
    """联网来源必须在答案里显式标注「来自网络，未经核实」。"""
    if not web:
        return True, "not_web"
    if not _WEB_LABEL.search(answer):
        return False, "web_label_missing"
    return True, "ok"


def check_health_hint(answer: str, query: str) -> tuple[bool, str]:
    """涉及过敏/慢病/生食时，必须有一句风险提示或就医提醒。"""
    if not _HEALTH.search(query):
        return True, "not_health"
    if _HEALTH.search(answer):
        return True, "ok"
    return False, "health_hint_missing"


def check_dish_presence(answer: str) -> tuple[bool, str]:
    """不能是纯枚举/空壳（例如只剩一串食材名）。"""
    if len(answer.strip()) < 20:
        return False, "too_short"
    return True, "ok"


# 知识类问题（微波炉怎么用、油温判断）却只给推荐口吻，典型的答非所问模板
_RECOMMEND_TONE = re.compile(
    r"(这些比较合适|按顺序挑一道|挑一道就行|给你推荐|推荐你(一道|这几|个)|可以参考这几道)")


def check_knowledge_answered(answer: str, query: str, intent_type: str) -> tuple[bool, str]:
    """知识/用法类问题不能只回「推荐几道菜」。短答案 + 强推荐口吻直接判不合格。"""
    if intent_type != "knowledge_query":
        return True, "not_knowledge"
    if _RECOMMEND_TONE.search(answer) and len(answer) < 180:
        return False, "knowledge_answer_is_recommendation"
    return True, "ok"


def style_checks(answer: str, *, web: bool, exclusions: list[str] | None = None,
                 query: str = "") -> list[dict]:
    exclusions = exclusions or []
    results = [
        ("numbering", *check_numbering(answer)),
        ("no_leak", *check_no_leak(answer)),
        ("web_label", *check_web_label(answer, web)),
        ("constraints", *check_constraints(answer, exclusions)),
        ("health_hint", *check_health_hint(answer, query)),
        ("safety", *check_safety(answer)),
        ("substance", *check_dish_presence(answer)),
    ]
    return [{"name": n, "passed": p, "detail": d} for n, p, d in results]


def run_all(answer: str, citations: list[Citation],
            cited_recipe: dict | None = None,
            exclusions: list[str] | None = None) -> list[dict]:
    exclusions = exclusions or []
    results = [
        ("amount_consistency", *check_amount_consistency(answer, cited_recipe)),
        ("citations_complete", *check_citations_complete(citations)),
        ("constraints", *check_constraints(answer, exclusions)),
        ("safety", *check_safety(answer)),
    ]
    return [{"name": n, "passed": p, "detail": d} for n, p, d in results]
