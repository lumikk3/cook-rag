"""置信区间与真实问法判定的单测（纯函数，不依赖外部服务）。"""
from __future__ import annotations

from cookrag.eval.metrics import bootstrap_ci
from cookrag.eval.real import _violates


def test_bootstrap_ci_empty():
    assert bootstrap_ci([]) is None


def test_bootstrap_ci_all_ones_is_degenerate():
    out = bootstrap_ci([1.0] * 10)
    assert out["mean"] == 1.0
    assert out["ci95"] == [1.0, 1.0]
    assert out["n"] == 10


def test_bootstrap_ci_is_deterministic_and_bounds_mean():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    a = bootstrap_ci(values, seed=7)
    b = bootstrap_ci(values, seed=7)
    assert a == b
    assert a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    assert 0.0 <= a["ci95"][0] and a["ci95"][1] <= 1.0


def test_constraint_violation_detects_time_and_exclusion():
    meta = {
        "a": {"time": 60, "ingredients": "牛肉 辣椒"},
        "b": {"time": 20, "ingredients": "鸡蛋 西红柿"},
    }
    assert _violates({"max_time": 30}, ["b", "a"], meta) is True
    assert _violates({"max_time": 30}, ["b"], meta) is False
    assert _violates({"exclusions": ["辣椒"]}, ["b", "a"], meta) is True
    assert _violates({"exclusions": ["香菜"]}, ["b", "a"], meta) is False
