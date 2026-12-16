"""LLM 双厂商路由：主/快模型各自独立的 base/key；FAST 留空则回落主模型。"""
from __future__ import annotations

import httpx

from cookrag.llm.client import OpenAIClient
from cookrag.settings import Settings


def _settings(**kw) -> Settings:
    base = dict(
        llm_main_api_base="https://main.example.com/v1",
        llm_main_api_key="key-main",
        llm_model_main="model-main",
        llm_fast_api_base="https://fast.example.com/v1",
        llm_fast_api_key="key-fast",
        llm_model_fast="model-fast",
    )
    base.update(kw)
    return Settings(**base)


def test_two_providers_get_two_connection_pools() -> None:
    c = OpenAIClient(_settings())
    assert isinstance(c._http_main, httpx.AsyncClient)
    assert c._http_fast is not c._http_main
    assert str(c._http_main.base_url).startswith("https://main.example.com")
    assert str(c._http_fast.base_url).startswith("https://fast.example.com")
    assert c._http_main.headers["authorization"] == "Bearer key-main"
    assert c._http_fast.headers["authorization"] == "Bearer key-fast"


def test_fast_fields_empty_reuses_main_pool() -> None:
    """FAST 两个字段留空 = 与主模型同一厂商，共用连接池（老配置零迁移）。"""
    c = OpenAIClient(_settings(llm_fast_api_base="", llm_fast_api_key=""))
    assert c._http_fast is c._http_main
    assert c._http_main.headers["authorization"] == "Bearer key-main"


def test_old_env_names_are_main_aliases() -> None:
    """旧变量名 LLM_API_BASE / LLM_API_KEY 仍然指向主模型（兼容老 .env）。"""
    s = Settings(LLM_API_BASE="https://old.example.com/v1", LLM_API_KEY="old-key")
    assert s.llm_main_api_base == "https://old.example.com/v1"
    assert s.llm_main_api_key == "old-key"


def test_llm_configured_semantics() -> None:
    assert _settings().llm_configured is True
    assert _settings(llm_main_api_key="").llm_configured is False
    assert _settings(llm_main_api_key="sk-xxx").llm_configured is False


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self._text = text

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self._text}}]}


class _FakeHttp:
    """记录请求并按 provider 名返回内容，用来断言路由到了哪个厂商。"""

    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.calls: list[dict] = []

    async def post(self, path: str, json: dict | None = None) -> _FakeResponse:
        self.calls.append(json or {})
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        return _FakeResponse(f"{self.name}:{(json or {}).get('model')}")


async def test_generate_routes_to_correct_provider() -> None:
    c = OpenAIClient(_settings())
    main, fast = _FakeHttp("main"), _FakeHttp("fast")
    c._http_main, c._http_fast = main, fast  # type: ignore[assignment]

    assert await c.generate("sys", "user") == "main:model-main"
    assert main.calls and not fast.calls

    assert await c.generate("sys", "user", fast=True) == "fast:model-fast"
    assert fast.calls and len(main.calls) == 1


async def test_main_failure_falls_back_to_fast_provider() -> None:
    """主厂商挂了 → 自动降级到快模型厂商（两者可不同 base/key）。"""
    c = OpenAIClient(_settings())
    main, fast = _FakeHttp("main", fail=True), _FakeHttp("fast")
    c._http_main, c._http_fast = main, fast  # type: ignore[assignment]

    assert await c.generate("sys", "user") == "fast:model-fast"
    assert main.calls and fast.calls
