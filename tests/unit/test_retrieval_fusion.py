"""T4 融合单测（规格书 16.3）：RRF 排序与通道加权。"""
from __future__ import annotations

from cookrag.common.models import Hit
from cookrag.retrieval.fusion import rrf_merge


def _hits(channel: str, dish_ids: list[str]) -> list[Hit]:
    return [Hit(dish_id=d, channel=channel, score=1.0 - i * 0.1) for i, d in enumerate(dish_ids)]


def test_rrf_ranks_by_reciprocal_rank() -> None:
    # A 在两路都排前，B 只在一路排前 → A 融合分更高
    channel_hits = {
        "vector": _hits("vector", ["A", "B", "C"]),
        "keyword": _hits("keyword", ["A", "C", "D"]),
    }
    merged = rrf_merge(channel_hits)
    assert merged[0].dish_id == "A"
    # 去重：A 只出现一次
    assert [m.dish_id for m in merged].count("A") == 1


def test_rrf_weights_change_order() -> None:
    # P 只在 a 路，Q 只在 b 路；默认并列时 P（先插入）在前，加大 b 权重后 Q 反超
    channel_hits = {
        "vector": _hits("vector", ["P"]),
        "keyword": _hits("keyword", ["Q"]),
    }
    default = rrf_merge(channel_hits)
    weighted = rrf_merge(channel_hits, weights={"keyword": 10.0})
    assert default[0].dish_id == "P"
    assert weighted[0].dish_id == "Q"


def test_rrf_presence_boost() -> None:
    # 同时出现在两路的菜应比只在一路的排前
    channel_hits = {
        "vector": _hits("vector", ["X", "Y"]),
        "keyword": _hits("keyword", ["Y"]),
    }
    assert rrf_merge(channel_hits)[0].dish_id == "Y"


def test_rrf_empty_channels() -> None:
    assert rrf_merge({}) == []
