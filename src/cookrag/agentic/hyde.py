"""HyDE：抽象口味问句先写一段「假设性菜谱描述」再检索。

为什么需要：语料 chunk 是「用料 + 步骤」，而「想吃有肉的硬菜，扎实一点」里没有一个词
出现在语料中，向量相似度天然低。HyDE 把愿望展开成一段像菜谱的文字，把向量拉回语料分布内。
只在「推荐类 + 没有菜名 + 没有可用食材」时启用，避免每次多花一次 LLM 调用。

另含知识题的关键词提炼：ES 的中文 match 按字打分，整句「切完生鸡肉的案板，冲一下就能
直接切黄瓜吗」会把「黄瓜」类菜谱顶到前面，而真正讲案板生熟的《如何洗碗》掉到第 63 位。
提炼成 4-8 个检索词后，《如何洗碗》稳定回到前二。
"""
from __future__ import annotations

import re

from ..common.logging import get_logger

log = get_logger("agentic.hyde")

SYSTEM = """你是菜谱检索的查询扩写器。把用户的口味愿望扩写成一段 40-70 字的「假设性菜谱片段」，
要求像菜谱正文：出现具体食材、做法动作、口感词。不要写「推荐」「可以试试」这类话，不要提问。
只输出这一段文字，不要解释。"""


async def expand(query: str, *, categories: list[str] | None = None,
                 offline: bool = False) -> str | None:
    if offline:
        return None
    cat_hint = f"（方向：{'、'.join(categories)}）" if categories else ""
    try:
        from ..llm.client import get_llm
        text = (await get_llm().generate(SYSTEM, f"用户说：{query}{cat_hint}", fast=True,
                                         temperature=0.3)).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("hyde_failed", error=str(exc)[:100])
        return None
    text = text.splitlines()[0].strip() if text else ""
    if len(text) < 8:
        return None
    return text[:120]


TERMS_SYSTEM = """你是菜谱检索的关键词提炼器。把用户的问题压缩成 4-8 个中文检索词，
用空格分隔。要保留问题里的具体对象、器具和风险词（例如：案板 生熟 交叉污染 食品安全），
去掉「吗/的/一下/就能/请问」这类虚词。不要输出标点和解释。"""

_TERM_SPLIT = re.compile(r"[\s,，、;；/]+")


async def expand_terms(query: str, *, offline: bool = False) -> list[str] | None:
    """知识题检索词提炼。失败返回 None，调用方沿用原句检索。"""
    if offline:
        return None
    try:
        from ..llm.client import get_llm
        raw = await get_llm().generate(TERMS_SYSTEM, f"问题：{query}", fast=True,
                                       temperature=0.0, max_tokens=60, no_think=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("expand_terms_failed", error=str(exc)[:100])
        return None
    terms = [t for t in _TERM_SPLIT.split((raw or "").strip()) if 1 < len(t) <= 12]
    if len(terms) < 2:
        return None
    return terms[:8]
