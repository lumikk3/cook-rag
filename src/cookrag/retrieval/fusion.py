"""结果融合（规格书 16.3）：RRF（Reciprocal Rank Fusion）按通道加权。"""
from __future__ import annotations

from ..common.models import Hit


def rrf_merge(
    channel_hits: dict[str, list[Hit]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> list[Hit]:
    """对多路命中按 RRF 融合；返回按融合分降序的去重 dish_id 列表（保留最高块）。"""
    weights = weights or {}
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for channel, hits in channel_hits.items():
        w = weights.get(channel, 1.0)
        ranked: set[str] = set()
        for rank, h in enumerate(hits):
            key = h.dish_id
            # DECISION: 同一通道里一道菜可能命中多个 chunk。RRF 是「文档级」排名，
            # 每个文档每路只应计一次（取最高位次），否则多块菜谱会被重复加分。
            if key in ranked:
                continue
            ranked.add(key)
            scores[key] = scores.get(key, 0.0) + w / (k + rank + 1)
            # 保留该 dish 得分最高的块作为代表
            if key not in best or h.score > best[key].score:
                best[key] = h
    merged = [best[did].model_copy(update={"score": scores[did]}) for did in scores]
    merged.sort(key=lambda x: x.score, reverse=True)
    return merged
