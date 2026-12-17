"""检索链路逻辑回归（2026-12-17 审查修复）。

- RRF 同一通道里一道菜命中多个 chunk 时只能计一次分；
- 「这道菜」只指代最近一轮出现的菜，不能被几轮之前的推荐劫持；
- 「为什么是这个答案」要进自解释分支；
- 给 judge 的必须是用户原话，不能退化成「想吃点合适的菜」。
"""
from __future__ import annotations

import pytest

from cookrag.agentic.explain import is_explain_request
from cookrag.common.models import Entities, Hit, IntentResult, IntentType
from cookrag.retrieval.fusion import rrf_merge


def test_rrf_counts_each_dish_once_per_channel() -> None:
    hits = [Hit(dish_id="A", chunk_id=f"a{i}", channel="vector", score=1.0)
            for i in range(4)]
    hits.append(Hit(dish_id="B", chunk_id="b0", channel="vector", score=1.0))
    merged = rrf_merge({"vector": hits})
    assert [m.dish_id for m in merged] == ["A", "B"]
    score_a = next(m.score for m in merged if m.dish_id == "A")
    score_b = next(m.score for m in merged if m.dish_id == "B")
    # A 的 4 个 chunk 不应叠加成 1/61+1/62+1/63+1/64
    assert score_a == pytest.approx(1 / 61)
    assert score_b == pytest.approx(1 / 65)


def test_last_dish_ignores_stale_turns(monkeypatch) -> None:
    import cookrag.memory.conversation as conv

    monkeypatch.setattr(conv, "_dish_names", lambda: {"柱候牛腩", "红烧肉"})
    history = [
        {"role": "assistant", "content": "推荐做柱候牛腩，很下饭。"},
        {"role": "user", "content": "怎么用微波炉"},
        {"role": "assistant", "content": "微波炉按火力分三档：强火煮、中火加工、弱火解冻。"},
    ]
    assert conv.last_dish(history) is None
    assert conv.resolve_anaphora("这道菜怎么做", history) == ("这道菜怎么做", False)

    history2 = [
        {"role": "user", "content": "想吃红烧肉"},
        {"role": "assistant", "content": "红烧肉先焯水再炒糖色。"},
    ]
    assert conv.last_dish(history2) == "红烧肉"


def test_explain_recognizes_why_this_answer() -> None:
    snap = {"candidates": [{"name": "柱候牛腩"}]}
    assert is_explain_request("为什么是这个答案", snap)
    assert is_explain_request("为什么这么答", snap)
    # 真知识问答不能被吞进解释分支
    assert not is_explain_request("为什么焯水要冷水下锅", snap)


def test_judge_query_keeps_user_question() -> None:
    from cookrag.orchestrator.orchestrator import Orchestrator

    intent = IntentResult(type=IntentType.KNOWLEDGE_QUERY, confidence=0.8,
                          entities=Entities())
    assert Orchestrator._judge_query(intent, "怎么用微波炉") == "怎么用微波炉"
    assert Orchestrator._judge_query(intent) == "想吃点合适的菜"


async def test_judge_loop_honors_reroute_when_partial(monkeypatch) -> None:
    """partial + reroute 必须真的换通道重试，不能被 usable_ids 直接放行。"""
    import cookrag.orchestrator.orchestrator as om
    from cookrag.agentic.judge import JudgeVerdict
    from cookrag.agentic.router import ChannelPlan
    from cookrag.common.models import Filters, ToolResult

    verdicts = [
        JudgeVerdict("partial", "route_wrong", ["d1"], "reroute", 0.5, "只覆盖一半", "llm"),
        JudgeVerdict("relevant", "judge_uncertain", ["d3"], "accept", 0.7, "可以", "llm"),
    ]
    seen_queries: list[str] = []

    async def fake_judge(query, candidates, **kw):
        seen_queries.append(query)
        return verdicts.pop(0)

    monkeypatch.setattr(om, "judge", fake_judge)

    orch = object.__new__(om.Orchestrator)
    orch._offline = False

    def fake_candidates(results):
        return [{"id": d["dish_id"], "name": d["dish_id"], "category": ["meat_dish"]}
                for r in results if isinstance(r, ToolResult)
                for d in (r.data or [])]

    monkeypatch.setattr(orch, "_candidates", fake_candidates)
    monkeypatch.setattr(orch, "_keep", lambda results, citations, ids: (results, citations))

    dispatched: list[tuple[str, object]] = []

    async def fake_dispatch(intent, query, out, uid, **kw):
        dispatched.append((query, kw.get("plan")))
        return [ToolResult(ok=True, data=[{"dish_id": "d3"}])], [], None

    monkeypatch.setattr(orch, "_dispatch", fake_dispatch)

    intent = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                          entities=Entities())
    results = [ToolResult(ok=True, data=[{"dish_id": "d1"}])]
    plan = ChannelPlan(["vector", "keyword"], "首轮")

    _, _, verdict, final_plan = await orch._judge_loop(
        intent, results, [], [], Filters(), plan, [], uid="u1", query="我想吃鸭子")

    assert verdict.verdict == "relevant"
    assert len(dispatched) == 1
    assert dispatched[0][0] == "我想吃鸭子"  # 纠正检索仍用用户原话
    assert final_plan is not plan  # 快照/链路要记录真正生效的通道
    assert seen_queries == ["我想吃鸭子", "我想吃鸭子"]
