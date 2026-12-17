"""图链接的 LLM 开关回归：曾出现 run_graph(use_llm_link=...) 参数没传下去，
导致评测里每条 query 都等一次 LLM 超时。"""
from __future__ import annotations

import pytest

from cookrag.eval.graph import _ablation_conclusion
from cookrag.retrieval import graph_link


class _Settings:
    retrieval_cfg = {"graph": {"link_llm": True}}
    offline_mode = False


@pytest.mark.asyncio
async def test_link_use_llm_false_skips_llm(monkeypatch):
    called = {"llm": 0}

    def fake_sync(*a, **k):
        return graph_link.LinkedEntities(), ["候选实体"]

    async def boom(*a, **k):
        called["llm"] += 1
        raise AssertionError("use_llm=False 时不应调用 LLM")

    monkeypatch.setattr(graph_link, "link_sync", fake_sync)
    monkeypatch.setattr(graph_link, "_llm_link", boom)

    out = await graph_link.link("测试问句", _Settings(), use_llm=False)

    assert out.empty
    assert called["llm"] == 0


@pytest.mark.asyncio
async def test_link_timed_forwards_flag(monkeypatch):
    seen = {}

    async def fake_link(query, settings=None, store=None, extra_terms=None, *,
                        use_llm=True):
        seen["use_llm"] = use_llm
        return graph_link.LinkedEntities(), 0.0

    monkeypatch.setattr(graph_link, "link", fake_link)
    await graph_link.link_timed("q", _Settings(), use_llm=False)
    assert seen["use_llm"] is False


def test_ablation_conclusion_reports_negative_delta_not_all_flat():
    text = _ablation_conclusion(-0.05, -0.05, 0.0, 20)
    assert "无正向增量" in text
    assert "-0.05" in text
    assert "四项全平" not in text
