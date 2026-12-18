"""查询理解：解析、规则兜底与反思模式三档。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from cookrag.agentic import critic_answer
from cookrag.agentic.critic_answer import evaluate, evaluate_async
from cookrag.agentic.query_plan import parse_plan, rule_plan
from cookrag.common.models import Citation
from cookrag.orchestrator.answer import _interleave_ids
from cookrag.settings import get_settings


def test_parse_clear_query_never_rewrites():
    p = parse_plan('{"clear": true, "rewritten": "红烧肉怎么做", "complex": false}',
                   query="红烧肉怎么做")
    assert p is not None
    assert p.clear is True
    assert p.rewritten is None
    assert p.complex is False


def test_parse_ambiguous_query_uses_rewrite():
    p = parse_plan(
        '{"clear": false, "rewritten": "红烧肉炖土豆要多长时间",'
        ' "complex": false, "reason": "补全指代"}',
        query="它要炖多久", resolved="它要炖多久")
    assert p is not None
    assert p.clear is False
    assert p.rewritten == "红烧肉炖土豆要多长时间"
    assert p.reason == "补全指代"


def test_parse_complex_requires_two_sub_questions():
    p = parse_plan(
        '{"clear": true, "complex": true, "sub_questions":'
        ' ["红烧肉怎么做", "配一道清淡的汤"]}', query="红烧肉怎么做，再配个汤")
    assert p is not None
    assert p.complex is True
    assert p.sub_questions == ["红烧肉怎么做", "配一道清淡的汤"]

    one = parse_plan('{"complex": true, "sub_questions": ["只拆出一个"]}',
                     query="随便")
    assert one is not None and one.complex is False


def test_rule_fallback_never_rewrites_clear_query():
    assert rule_plan("红烧肉怎么做").rewritten is None
    plan = rule_plan("来个三菜一汤")
    assert plan.complex is True
    assert 3 <= len(plan.sub_questions) <= 4


def test_critic_light_skips_llm(monkeypatch):
    monkeypatch.setattr(critic_answer, "get_settings",
                        lambda: SimpleNamespace(reflex_mode="light",
                                                critic_timeout_s=2.0))
    monkeypatch.setattr(critic_answer, "answer_relevance",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应调用")))
    v = evaluate("红烧肉用五花肉 500 克。", [])
    assert v.accepted is True


async def test_critic_full_adds_llm_relevance(monkeypatch):
    monkeypatch.setattr(critic_answer, "get_settings",
                        lambda: SimpleNamespace(reflex_mode="full",
                                                critic_timeout_s=2.0))

    async def fake_rel(*a, **k):
        return False, "答非所问"

    monkeypatch.setattr(critic_answer, "answer_relevance", fake_rel)
    v = await evaluate_async("红烧肉用五花肉 500 克。", [], query="红烧肉怎么做",
                             intent_type="recipe_detail")
    assert v.llm_checked is True
    assert v.accepted is False
    assert v.action == "rewrite"
    assert "answer_relevance" in v.failed_checks


async def test_critic_off_accepts_without_checks(monkeypatch):
    monkeypatch.setattr(critic_answer, "get_settings",
                        lambda: SimpleNamespace(reflex_mode="off",
                                                critic_timeout_s=2.0))
    v = await evaluate_async("", [], query="任意", intent_type="recipe_detail")
    assert v.accepted is True
    assert v.action == "accept"


def test_critic_citation_check_triggers_expand(monkeypatch):
    monkeypatch.setattr(critic_answer, "get_settings",
                        lambda: SimpleNamespace(reflex_mode="light",
                                                critic_timeout_s=2.0))
    bad = Citation(dish_id="", display_name="红烧肉", source_path="")
    v = evaluate("红烧肉用五花肉 500 克。", [bad])
    assert v.accepted is False
    assert v.action == "expand"


def test_interleave_keeps_every_sub_question_represented():
    groups = [["a1", "a2", "a3"], ["b1", "b2"], ["c1"]]
    ids = _interleave_ids(groups, per_group=2, limit=5)
    assert ids == ["a1", "b1", "c1", "a2", "b2"]


@pytest.mark.skipif(not (get_settings().processed_dir / "recipes.jsonl").exists(),
                    reason="需要本地语料验证实体快路径")
async def test_clear_query_uses_rule_fast_path(monkeypatch):
    import cookrag.agentic.query_plan as qp
    import cookrag.llm.client as lc

    monkeypatch.setattr(qp, "_cfg", lambda: {"enabled": True, "fast_path": True})
    called: list[str] = []

    class FakeLLM:
        async def generate(self, *args, **kwargs):
            called.append("llm")
            return "{}"

    monkeypatch.setattr(lc, "get_llm", lambda: FakeLLM())
    plan = await qp.plan_query("黄油鸡怎么做")
    assert plan.source == "rule"
    assert plan.reason.startswith("规则快路径")
    assert called == []
    assert qp._rule_fast_path("这个怎么做") is None
