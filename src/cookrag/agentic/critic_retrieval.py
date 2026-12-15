"""检索评估 critic（规格 11.5 / T20）：只看条数的硬信号，相关性交给 judge。

DECISION: 不再按绝对分数判定。RRF 融合分是倒数排名和（0.01–0.05 量级），
bge-reranker 对陈述句的分数也只有 0.05 量级，任何绝对阈值都会误判「没货」。
这里只回答「有没有召回候选」；能不能用由 `agentic.judge` 判。

DECISION（2026-12-15 阈值调整）：命中条数的取用规则是「够则封顶、不够则全用」——
命中 >= MIN_HITS 就拿 MIN_HITS 条，命中在 (0, MIN_HITS) 之间有几条用几条，只有一条都没命中
才算不充分去 expand。原阈值 3 会把「糖色怎么炒才不发苦」这类语料里只对应 2 条的问题误判成
「库里没有」，白白多跑一轮改写甚至联网。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common.models import Hit

MIN_HITS = 2


@dataclass
class RetrievalVerdict:
    sufficient: bool
    action: str  # accept | expand
    reasons: list[str] = field(default_factory=list)
    used: int = 0  # 实际取用的命中条数（够则 = MIN_HITS，不够则 = 命中数）


def evaluate(query: str, hits: list[Hit], *, ignore_score: bool = False) -> RetrievalVerdict:
    """ignore_score 参数保留兼容：本函数已不使用分数。"""
    if not hits:
        return RetrievalVerdict(False, "expand", ["empty_hits"], used=0)
    used = min(len(hits), MIN_HITS)
    reasons = ["ok", f"used:{used}"]
    if len(hits) < MIN_HITS:
        # 少于固定值但大于零：这几条照用，只是留个痕，方便回看「当时语料只对应到一条」
        reasons.append(f"few_hits_accepted:{len(hits)}")
    return RetrievalVerdict(True, "accept", reasons, used=used)
