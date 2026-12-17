"""2026-12-17 工程审查修复的回归测试。

- PG 降级时注册的账号必须能登录（内存里也要存口令哈希）；
- 领域异常（E_SQL_REJECTED 等）不被重试层包装成 E_UPSTREAM；
- 决策快照按 uid 分桶，会话编号相同也不会跨用户读写；
- 用户明确「记住」的偏好写进画像（manual/active），而不是只回一句「记下了」。
"""
from __future__ import annotations

import pytest

from cookrag.common.errors import ESQLRejected, EUpstream
from cookrag.common.models import Entities, IntentResult, IntentType
from cookrag.common.retry import call_with_timeout
from cookrag.memory.decision import _key


def test_decision_snapshot_key_scoped_by_user() -> None:
    assert _key("web-abc", "u1") != _key("web-abc", "u2")
    assert _key("web-abc", "u1").startswith("decision:u1:")


async def test_domain_error_passes_through_and_is_not_retried() -> None:
    calls = 0

    async def raises_domain_error() -> None:
        nonlocal calls
        calls += 1
        raise ESQLRejected("模板不在白名单")

    with pytest.raises(ESQLRejected):
        await call_with_timeout(raises_domain_error, timeout_s=2, retries=2)
    assert calls == 1


async def test_generic_error_still_maps_to_upstream() -> None:
    async def raises_network_error() -> None:
        raise RuntimeError("connection reset")

    with pytest.raises(EUpstream):
        await call_with_timeout(raises_network_error, timeout_s=2, retries=0)


async def test_degraded_account_can_register_and_login(monkeypatch, tmp_path) -> None:
    import cookrag.security.accounts as accounts

    async def no_pool():
        return None

    monkeypatch.setattr(accounts._POOL, "get", no_pool)
    monkeypatch.setattr(accounts, "tenant_dir", lambda uid: tmp_path / str(uid))
    store = accounts.AccountStore()

    user = await store.register("Degraded1", "abc12345")
    logged = await store.login("degraded1", "abc12345")
    assert logged["uid"] == user["uid"]

    with pytest.raises(accounts.AuthError) as wrong:
        await store.login("degraded1", "wrongpass1")
    assert wrong.value.code == "E_CREDENTIALS"

    with pytest.raises(accounts.AuthError) as unknown:
        await store.login("no-such-user", "abc12345")
    assert unknown.value.code == "E_CREDENTIALS"


async def test_explicit_preference_is_persisted_as_manual(monkeypatch) -> None:
    import cookrag.orchestrator.orchestrator as orchestrator

    captured: dict = {}

    class FakeStore:
        async def upsert_items(self, uid, items, **kw):
            captured["uid"] = uid
            captured["items"] = items
            captured["kw"] = kw
            return [{"kind": i["kind"], "value": i["value"]} for i in items]

    monkeypatch.setattr(orchestrator, "get_profile_store", lambda: FakeStore())
    orch = object.__new__(orchestrator.Orchestrator)
    orch._offline = True  # 跳过 LLM 抽取，走意图兜底路径

    intent = IntentResult(type=IntentType.PREFERENCE_UPDATE, confidence=0.8,
                          entities=Entities(exclusions=["香菜"]))
    rows = await orch._store_explicit_preferences("u1", "记住我不吃香菜", intent, "web-x")

    assert rows == [{"kind": "dislike", "value": "香菜"}]
    assert captured["items"][0]["value"] == "香菜"
    assert captured["kw"]["origin"] == "manual"
    assert captured["kw"]["status"] == "active"


async def test_allergy_preference_falls_back_to_query(monkeypatch) -> None:
    import cookrag.orchestrator.orchestrator as orchestrator

    captured: dict = {}

    class FakeStore:
        async def upsert_items(self, uid, items, **kw):
            captured["items"] = items
            return [{"kind": i["kind"], "value": i["value"]} for i in items]

    monkeypatch.setattr(orchestrator, "get_profile_store", lambda: FakeStore())
    orch = object.__new__(orchestrator.Orchestrator)
    orch._offline = True

    intent = IntentResult(type=IntentType.PREFERENCE_UPDATE, confidence=0.8,
                          entities=Entities())
    rows = await orch._store_explicit_preferences("u1", "我对花生过敏", intent, "web-x")

    assert rows == [{"kind": "allergy", "value": "花生"}]
    assert captured["items"][0]["kind"] == "allergy"


def test_preference_render_only_confirms_when_written() -> None:
    from cookrag.common.models import ToolResult
    from cookrag.orchestrator.render import render_answer

    intent = IntentResult(type=IntentType.PREFERENCE_UPDATE, confidence=0.8,
                          entities=Entities())
    written = render_answer(intent, [ToolResult(ok=True, data={"items": [
        {"kind": "dislike", "value": "香菜"}]})], "记住我不吃香菜")
    nothing = render_answer(intent, [ToolResult(ok=True, data={"items": []})], "记住点东西")
    assert "记下了" in written
    assert "记下了" not in nothing
