"""检索评估单测：「够则封顶、不够则全用」的条数规则。"""
from __future__ import annotations

from cookrag.agentic.critic_retrieval import MIN_HITS, evaluate
from cookrag.common.models import Hit


def _hits(n: int) -> list[Hit]:
    return [Hit(dish_id=f"meat_dish/菜{i}", channel="vector", score=0.03) for i in range(n)]


def test_min_hits_is_two() -> None:
    assert MIN_HITS == 2


def test_empty_hits_expand() -> None:
    v = evaluate("糖色怎么炒才不发苦", [])
    assert v.sufficient is False and v.action == "expand" and v.used == 0
    assert "empty_hits" in v.reasons


def test_single_hit_accepted_and_used() -> None:
    v = evaluate("糖色怎么炒才不发苦", _hits(1))
    assert v.sufficient is True and v.action == "accept"
    assert v.used == 1  # 少于固定值且大于零 → 有几条用几条
    assert "few_hits_accepted:1" in v.reasons


def test_exact_threshold_used_equals_min() -> None:
    v = evaluate("红烧肉怎么做", _hits(MIN_HITS))
    assert v.sufficient is True and v.used == MIN_HITS
    assert "few_hits_accepted" not in " ".join(v.reasons)


def test_plenty_of_hits_capped_at_min() -> None:
    v = evaluate("红烧肉怎么做", _hits(9))
    assert v.sufficient is True and v.used == MIN_HITS  # 够了也只取固定值
    assert f"used:{MIN_HITS}" in v.reasons
