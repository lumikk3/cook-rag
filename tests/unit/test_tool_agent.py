"""模型工具循环的单测：用脚本化假 LLM，不依赖真实网络与数据库。"""
from __future__ import annotations

import json

import pytest

from cookrag.agentic import tool_agent
from cookrag.common.models import Citation, ToolResult


class FakeLLM:
    def __init__(self, script: list[dict], rewrite: str = ""):
        self.script = list(script)
        self.rewrite = rewrite
        self.calls = 0
        self.seen: list[list[dict]] = []

    async def chat(self, messages, *, tools=None, **kw):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        assert self.script, "脚本已用尽"
        return self.script.pop(0)

    async def generate(self, *a, **kw):
        return self.rewrite


class FakeRegistry:
    def __init__(self, results: dict | None = None):
        self.called: list[tuple[str, dict]] = []
        self.results = results or {}

    async def call(self, name, **kw):
        self.called.append((name, kw))
        if name in self.results:
            return self.results[name]
        return ToolResult(
            ok=True,
            data=[{"dish_id": "meat_dish/红烧肉/南派红烧肉", "name": "南派红烧肉",
                   "score": 0.91, "time_minutes": 90, "difficulty": 3,
                   "category": ["meat_dish"]}],
            citations=[Citation(dish_id="meat_dish/红烧肉/南派红烧肉",
                                display_name="南派红烧肉",
                                source_path="dishes/meat_dish/红烧肉/南派红烧肉.md")],
        )


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


@pytest.mark.asyncio
async def test_agent_tool_call_then_answer(monkeypatch):
    llm = FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c1", "search_recipes", {"query": "红烧肉"})]},
        {"role": "assistant", "content": "推荐南派红烧肉，慢炖 90 分钟。"},
    ])
    reg = FakeRegistry()
    monkeypatch.setattr(tool_agent, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(tool_agent, "get_registry", lambda: reg)

    out = await tool_agent.run_agent("红烧肉怎么做", None, max_steps=4, max_tool_calls=4)

    assert out.tool_calls == 1
    assert reg.called[0][0] == "search_recipes"
    assert out.answer.startswith("推荐南派红烧肉")
    assert out.citations and out.citations[0].display_name == "南派红烧肉"
    assert any(t.get("span") == "agent_tool" and t.get("ok") for t in out.trace)
    assert out.candidates and out.candidates[0]["dish_id"] == "meat_dish/红烧肉/南派红烧肉"


@pytest.mark.asyncio
async def test_agent_unknown_tool_recovers(monkeypatch):
    llm = FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c1", "rm_rf", {"path": "/"})]},
        {"role": "assistant", "content": "这个我做不了，换成菜谱问题吧。"},
    ])
    reg = FakeRegistry()
    monkeypatch.setattr(tool_agent, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(tool_agent, "get_registry", lambda: reg)

    out = await tool_agent.run_agent("随便", None, max_steps=3, max_tool_calls=3)

    assert out.tool_calls == 1
    assert reg.called == []                      # 未开放工具不能进注册表
    assert any(t.get("span") == "agent_tool" and not t.get("ok") for t in out.trace)
    assert "做不了" in out.answer


@pytest.mark.asyncio
async def test_agent_tool_budget_forces_finalize(monkeypatch):
    llm = FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c1", "search_recipes", {"query": "红烧肉"})]},
        {"role": "assistant", "content": "预算用尽后的最终回答：南派红烧肉。"},
    ])
    reg = FakeRegistry()
    monkeypatch.setattr(tool_agent, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(tool_agent, "get_registry", lambda: reg)

    out = await tool_agent.run_agent("红烧肉怎么做", None, max_steps=2, max_tool_calls=0)

    assert out.tool_calls == 0
    assert out.exhausted is True
    assert "最终回答" in out.answer
    assert any(t.get("span") == "agent_finalize" for t in out.trace)


@pytest.mark.asyncio
async def test_agent_tool_error_is_observation(monkeypatch):
    llm = FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c1", "get_recipe_by_id", {"dish_id": "不存在"})]},
        {"role": "assistant", "content": "库里没有这道菜的原文。"},
    ])
    reg = FakeRegistry({"get_recipe_by_id": ToolResult(
        ok=False, error_type="E_NOT_FOUND", message="未找到 dish_id")})
    monkeypatch.setattr(tool_agent, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(tool_agent, "get_registry", lambda: reg)

    out = await tool_agent.run_agent("不存在怎么做", None, max_steps=3, max_tool_calls=3)

    assert out.tool_calls == 1
    assert any(t.get("span") == "agent_tool" and t.get("error") == "E_NOT_FOUND"
               for t in out.trace)
    assert "没有这道菜" in out.answer


@pytest.mark.asyncio
async def test_agent_budget_mid_batch_keeps_tool_messages_complete(monkeypatch):
    llm = FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c1", "search_recipes", {"query": "红烧肉"}),
            _tool_call("c2", "search_recipes", {"query": "土豆"}),
            _tool_call("c3", "search_recipes", {"query": "汤"})]},
        {"role": "assistant", "content": "基于已有结果回答：南派红烧肉。"},
    ])
    reg = FakeRegistry()
    monkeypatch.setattr(tool_agent, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(tool_agent, "get_registry", lambda: reg)

    out = await tool_agent.run_agent("红烧肉怎么做", None, max_steps=2, max_tool_calls=1)

    assert out.tool_calls == 1
    assert out.exhausted is True
    # 第二次调用时，assistant 消息里的每个 tool_call_id 都必须有对应的 tool 消息
    second = llm.seen[1]
    assistant = next(m for m in second if m.get("tool_calls"))
    want = {c["id"] for c in assistant["tool_calls"]}
    got = {m.get("tool_call_id") for m in second if m.get("role") == "tool"}
    assert want and want <= got
