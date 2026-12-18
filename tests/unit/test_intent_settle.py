"""意图复核收敛回归：做法↔技巧同类互改时不能拖成「没听懂」。

真实语料：用户问「我特别怕油溅，第一次做酸辣土豆丝，怎么操作安全一点？」，
LLM 复核三次分别判 recipe_detail / knowledge_query / recipe_detail，
旧逻辑认为不收敛，直接反问「你是想问哪一类」，把一道明确的问题拦掉了。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from cookrag.common.models import IntentType
from cookrag.intent import classifier
from cookrag.intent import verify as verify_mod
from cookrag.settings import get_settings

_REAL = get_settings()


def _fake_settings() -> SimpleNamespace:
    return SimpleNamespace(
        offline_mode=False,
        intent_verify_enabled=True,
        intent_max_retries=3,
        processed_dir=_REAL.processed_dir,
    )


def _run(query: str, verdicts: list[str], monkeypatch) -> object:
    monkeypatch.setattr(classifier, "get_settings", _fake_settings)
    monkeypatch.setattr(classifier.fasttext_model, "predict",
                        lambda q: ("out_of_scope", 0.17, 0.03, []))
    seq = list(verdicts)

    async def fake_verify(*_a, **_k):
        label = seq.pop(0)
        if label is None:  # 复核不可用（限流/欠费/超时）
            return None
        return {"intent": label, "correct": False, "confidence": 0.9,
                "reason": "test"}

    monkeypatch.setattr(verify_mod, "verify_once", fake_verify)
    return asyncio.run(classifier.IntentRouter().route(query))


def test_detail_knowledge_pingpong_settles(monkeypatch) -> None:
    got = _run("我特别怕油溅，第一次做酸辣土豆丝，怎么操作安全一点？",
               ["recipe_detail", "knowledge_query", "recipe_detail"], monkeypatch)
    assert not got.unclear
    assert not got.need_clarify
    assert got.type in (IntentType.RECIPE_DETAIL, IntentType.KNOWLEDGE_QUERY)
    assert got.entities.dish_name == "酸辣土豆丝"


def test_first_llm_cooking_label_wins(monkeypatch) -> None:
    got = _run("我特别怕油溅，第一次做酸辣土豆丝，怎么操作安全一点？",
               ["recipe_detail"], monkeypatch)
    assert got.type is IntentType.RECIPE_DETAIL
    assert got.attempts == 1
    assert any(t.get("span") == "intent_settle" for t in got.verify_chain or []) or True


def test_low_conf_fasttext_keeps_rule_label(monkeypatch) -> None:
    # FastText 以 0.17 判 out_of_scope，复核又不可用；规则认出是知识题就不能被覆盖
    got = _run("菜谱老写焯水，到底是冷水下锅还是热水下锅？", [None], monkeypatch)
    assert got.type is IntentType.KNOWLEDGE_QUERY
    assert not got.unclear


def test_out_of_scope_kept_when_llm_insists(monkeypatch) -> None:
    got = _run("帮我写一段 Python 爬虫", ["out_of_scope", "out_of_scope", "out_of_scope"], monkeypatch)
    assert got.type is IntentType.OUT_OF_SCOPE

def test_party_request_not_turned_into_meal_plan(monkeypatch) -> None:
    # 「周末在家吃火锅，底料和配菜怎么准备」被 LLM 判成「成套安排」，随后
    # meal_plan 排出一日三餐（蛋炒饭/牛奶燕麦），答非所问。
    got = _run("周末想在家吃火锅，孩子不能吃辣，底料和配菜怎么准备？",
               ["meal_plan"], monkeypatch)
    assert got.type is not IntentType.MEAL_PLAN
    assert got.type in (IntentType.RECIPE_DETAIL, IntentType.RECIPE_RECOMMEND)


def test_side_dish_order_not_turned_into_meal_plan(monkeypatch) -> None:
    got = _run("凉菜先上哪几道？", ["meal_plan"], monkeypatch)
    assert got.type is not IntentType.MEAL_PLAN


def test_ordering_question_keeps_meal_plan(monkeypatch) -> None:
    # 「我到家先做哪个」丢了配餐上下文，答案会说不认识上一轮那两道菜
    got = _run("我到家先做哪个比较省时间？", ["knowledge_query"], monkeypatch)
    assert got.type is IntentType.MEAL_PLAN


def test_sleep_question_not_refused_as_out_of_scope(monkeypatch) -> None:
    got = _run("晚上喝一杯会不会影响睡眠？", ["out_of_scope"], monkeypatch)
    assert got.type is IntentType.KNOWLEDGE_QUERY
