"""忌口校验：否定语境不算违规（2026-12-15）。

早期 `check_constraints` 只做字面命中判断，实测「还不辣」「一点辣都不放」
都被判成违反忌口，白白触发一次改写。这里把两类边界钉住。
"""
from cookrag.agentic.checks import check_constraints


def test_plain_violation_is_caught():
    ok, detail = check_constraints("最后撒一把香菜和葱花", ["香菜"])
    assert ok is False
    assert "香菜" in detail


def test_negated_mention_passes():
    ok, _ = check_constraints("这道菜没有香菜，放心吃", ["香菜"])
    assert ok is True


def test_no_spice_phrasing_passes():
    ok, _ = check_constraints("推荐白菜猪肉炖粉条，还不辣，一点辣都不放", ["辣"])
    assert ok is True


def test_spicy_recommendation_still_fails():
    ok, _ = check_constraints("推荐水煮牛肉，麻辣鲜香很下饭", ["辣"])
    assert ok is False


def test_empty_exclusions_always_ok():
    ok, _ = check_constraints("随便什么答案", [])
    assert ok is True
