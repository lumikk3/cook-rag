"""T18 验收单测：查询改写与问题分解的规则逻辑。"""
from __future__ import annotations

from cookrag.agentic.decompose import decompose, should_decompose
from cookrag.agentic.rewrite import rewrite, should_adopt, should_rewrite


def test_short_query_triggers_rewrite():
    ok, reason = should_rewrite("肉")
    assert ok and reason == "short_query"


def test_vague_triggers_rewrite():
    ok, _ = should_rewrite("今晚吃什么")
    assert ok


def test_specific_no_rewrite():
    ok, _ = should_rewrite("红烧肉怎么做")
    assert not ok


def test_rewrite_candidates_limits():
    cands = rewrite("红烧肉")
    assert 1 <= len(cands) <= 3
    assert all(len(c) <= 40 for c in cands)
    assert "红烧肉" not in cands  # 原 query 不在候选中


def test_adopt_when_hits_improve():
    assert should_adopt(5, 8) is True
    assert should_adopt(5, 5) is False  # 未达 1.2×


def test_decompose_three_dish_one_soup():
    assert should_decompose("来个三菜一汤")
    subs = decompose("来个三菜一汤")
    assert 3 <= len(subs) <= 4
    assert all(s["parallel"] for s in subs)  # 分解结果必须真并行
