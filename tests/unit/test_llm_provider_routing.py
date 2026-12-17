"""LLM 双厂商路由：主/快模型各自独立的 base/key；FAST 留空则回落主模型。"""
from __future__ import annotations

import httpx
import pytest

from cookrag.common.errors import EUpstream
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

    def __init__(self, name: str, *, fail: bool = False, text: str | None = None) -> None:
        self.name = name
        self.fail = fail
        self.text = text
        self.calls: list[dict] = []

    async def post(self, path: str, json: dict | None = None) -> _FakeResponse:
        self.calls.append(json or {})
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        text = self.text if self.text is not None else f"{self.name}:{(json or {}).get('model')}"
        return _FakeResponse(text)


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


def test_vision_model_gets_its_own_pool() -> None:
    c = OpenAIClient(_settings(llm_model_vision="model-vis",
                               llm_vision_api_base="https://vis.example.com/v1",
                               llm_vision_api_key="key-vis"))
    assert c._http_vision is not None
    assert c._http_vision is not c._http_main
    assert c._http_vision is not c._http_fast
    assert str(c._http_vision.base_url).startswith("https://vis.example.com")
    assert c._http_vision.headers["authorization"] == "Bearer key-vis"


async def test_mm_routes_to_vision_model_not_text_tiers() -> None:
    """配了视觉模型就只打它，不能把图发给纯文本的主/快档位。"""
    c = OpenAIClient(_settings(llm_model_vision="model-vis"))
    main, fast, vis = _FakeHttp("main"), _FakeHttp("fast"), _FakeHttp("vis")
    c._http_main, c._http_fast = main, fast  # type: ignore[assignment]
    c._http_vision = vis  # type: ignore[assignment]

    out = await c.generate_mm("sys", "看图", image_b64="aGk=", mime="image/png")
    assert out == "vis:model-vis"
    assert vis.calls and not main.calls and not fast.calls


async def test_no_think_disables_reasoning_in_request() -> None:
    c = OpenAIClient(_settings())
    main = _FakeHttp("main")
    c._http_main, c._http_fast = main, _FakeHttp("fast")  # type: ignore[assignment]

    await c.generate("sys", "user", no_think=True)
    assert main.calls[-1]["thinking"] == {"type": "disabled"}


async def test_empty_content_raises_meaningful_error() -> None:
    """推理模型把 max_tokens 用在 reasoning_content 上时 content 为空；
    不能报成 EUpstream: None，必须能区分「空内容」与「上游挂了」。"""
    c = OpenAIClient(_settings())
    main, fast = _FakeHttp("main", text=""), _FakeHttp("fast", text="")
    c._http_main, c._http_fast = main, fast  # type: ignore[assignment]

    with pytest.raises(EUpstream, match="空内容"):
        await c.generate("sys", "user")
