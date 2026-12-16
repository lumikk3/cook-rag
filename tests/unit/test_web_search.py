"""联网检索单测：出网脱敏 / 未配置降级 / 每日配额 / 搜索词清洗。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from cookrag.orchestrator.orchestrator import web_safe_query
from cookrag.tools import web as web_mod


def _settings(**kw) -> SimpleNamespace:
    base = dict(
        web_search_enabled=True,
        web_search_provider="tavily",
        web_search_api_key="tvly-test",
        web_search_timeout_s=2.0,
        web_search_max_results=3,
        web_search_cache_ttl_s=60,
        web_search_daily_quota=200,
        redis_url="redis://localhost:6379/0",
        routing_cfg={},  # web.py 优先读 routing.yaml 的 web.max_results，空 dict 走 env 兜底
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def outbound(monkeypatch) -> dict:
    """把真正的搜索后端、缓存、配额都换成内存实现，只观察「出网 query」。"""
    seen: dict = {}

    async def fake_provider(q: str, _key: str, _n: int, _timeout: float) -> list[dict]:
        seen["query"] = q
        return [{"title": "标题", "url": "https://example.com/x", "snippet": "摘要"}]

    async def no_cache(_q: str) -> None:
        return None

    async def no_set(_q: str, _r: list[dict]) -> None:
        return None

    async def quota_ok() -> tuple[bool, int]:
        return True, 1

    monkeypatch.setattr(web_mod, "_PROVIDERS", {"tavily": fake_provider})
    monkeypatch.setattr(web_mod, "_cache_get", no_cache)
    monkeypatch.setattr(web_mod, "_cache_set", no_set)
    monkeypatch.setattr(web_mod, "_quota_take", quota_ok)
    return seen


async def test_pii_is_redacted_before_outbound(monkeypatch, outbound) -> None:
    monkeypatch.setattr(web_mod, "get_settings", lambda: _settings())
    res = await web_mod.WebSearchTool().run("柠檬鸡爪怎么做，电话13812345678")
    assert res.ok
    assert "13812345678" not in outbound["query"]
    assert "[手机号]" in outbound["query"]
    assert res.trace["redacted"] is True


async def test_email_and_idcard_are_redacted(monkeypatch, outbound) -> None:
    monkeypatch.setattr(web_mod, "get_settings", lambda: _settings())
    res = await web_mod.WebSearchTool().run("腌笃鲜怎么做，有事发 a@b.com 或 110101199001011234")
    assert res.ok
    assert "a@b.com" not in outbound["query"]
    assert "110101199001011234" not in outbound["query"]
    assert "[邮箱]" in outbound["query"] and "[身份证]" in outbound["query"]


async def test_unconfigured_degrades_without_exception(monkeypatch) -> None:
    monkeypatch.setattr(web_mod, "get_settings", lambda: _settings(web_search_provider="none"))
    res = await web_mod.WebSearchTool().run("随便问问")
    assert not res.ok
    assert res.error_type == "E_WEB_UNAVAILABLE"
    assert res.trace["configured"] is False


async def test_missing_key_degrades(monkeypatch, outbound) -> None:
    monkeypatch.setattr(web_mod, "get_settings", lambda: _settings(web_search_api_key=""))
    res = await web_mod.WebSearchTool().run("红烧肉怎么做")
    assert not res.ok and res.error_type == "E_WEB_UNAVAILABLE"
    assert "query" not in outbound


async def test_daily_quota_blocks_the_call(monkeypatch, outbound) -> None:
    monkeypatch.setattr(web_mod, "get_settings", lambda: _settings(web_search_daily_quota=2))

    async def exhausted() -> tuple[bool, int]:
        return False, 3

    monkeypatch.setattr(web_mod, "_quota_take", exhausted)
    res = await web_mod.WebSearchTool().run("天妇罗面糊为什么用冰水")
    assert not res.ok
    assert res.error_type == "E_WEB_QUOTA"
    assert "query" not in outbound  # 配额用完就不该再调后端


def test_web_safe_query_drops_pref_and_pii_clauses() -> None:
    q = web_safe_query("天妇罗面糊为什么用冰水，我过敏不吃花生，手机[手机号]")
    assert q == "天妇罗面糊为什么用冰水"
