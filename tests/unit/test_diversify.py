"""开放推荐候选池随机化（retrieval/diversify）的单测。"""
from __future__ import annotations

import random

from cookrag.retrieval import diversify


def _enable(monkeypatch, on: bool = True) -> None:
    monkeypatch.setattr(diversify, "shuffle_enabled", lambda: on)


def test_shuffle_keeps_items_outside_window(monkeypatch):
    _enable(monkeypatch)
    items = list(range(10))
    out = diversify.shuffle_pool(items, window=4)
    assert out[4:] == items[4:]
    assert sorted(out[:4]) == items[:4]


def test_shuffle_disabled_returns_original(monkeypatch):
    _enable(monkeypatch, on=False)
    items = list(range(10))
    assert diversify.shuffle_pool(items) == items


def test_shuffle_window_can_change_order(monkeypatch):
    _enable(monkeypatch)
    orders = set()
    for seed in range(5):
        random.seed(seed)
        orders.add(tuple(diversify.shuffle_pool(list(range(8)), window=8)))
    assert len(orders) > 1
