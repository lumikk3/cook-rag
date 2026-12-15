"""LLM 客户端（规格书 6.1 / 13）：统一接口，离线用模板兜底，不阻塞。"""
from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from ..common.errors import EUpstream
from ..common.logging import get_logger
from ..common.models import IntentResult
from ..common.retry import call_with_timeout
from ..settings import Settings, get_settings

log = get_logger("llm")


class LLMClient(ABC):
    @abstractmethod
    async def generate(self, system: str, user: str, **kw) -> str: ...

    async def generate_mm(self, system: str, user: str, *, image_b64: str = "",
                          mime: str = "image/jpeg", fast: bool = True, **kw) -> str:
        """多模态生成（图片 + 文字）。默认退化成纯文本，保证不支持的 provider 不炸。"""
        if not image_b64:
            return await self.generate(system, user, fast=fast, **kw)
        return ""

    async def refine_intent(self, query: str, result: IntentResult) -> IntentResult:
        # 默认不校正；子类可覆写
        return result


class OpenAIClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._model_main = settings.llm_model_main
        self._model_fast = settings.llm_model_fast
        self._http = httpx.AsyncClient(base_url=settings.llm_api_base,
                                       headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                                       timeout=30.0)

    async def generate(self, system: str, user: str, *, fast: bool = False, **kw) -> str:
        # 主模型偶发 429/5xx 时先退避重试，再降级到快模型，避免整轮回答直接报 E_UPSTREAM
        import asyncio

        models = [self._model_fast if fast else self._model_main]
        if not fast:
            models.append(self._model_fast)
        last_exc: Exception | None = None
        for model in models:
            for attempt in range(1):
                body = {
                    "model": model,
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user}],
                    "temperature": kw.get("temperature", 0.3),
                }

                async def _call():
                    r = await self._http.post("/chat/completions", json=body)
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]["content"]

                try:
                    text = await call_with_timeout(_call, timeout_s=20.0)
                    if text:
                        return text
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    log.warning("llm_generate_retry", model=model, attempt=attempt,
                                error=str(exc)[:120])
            await asyncio.sleep(0.4)
        raise EUpstream(message=str(last_exc)) from last_exc

    async def generate_mm(self, system: str, user: str, *, image_b64: str = "",
                          mime: str = "image/jpeg", fast: bool = True, **kw) -> str:
        """图片 + 文字。上游不支持 image_url 时抛错，由调用方降级到 CLIP-only。"""
        if not image_b64:
            return await self.generate(system, user, fast=fast, **kw)
        model = self._model_fast if fast else self._model_main
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "image_url",
                     "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                ]},
            ],
            "temperature": kw.get("temperature", 0.1),
        }

        async def _call():
            r = await self._http.post("/chat/completions", json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

        return await call_with_timeout(_call, timeout_s=float(kw.get("timeout_s", 30.0)))


class OfflineLLM(LLMClient):
    """离线模式：不生成自然语言答案，编排器会用模板渲染（规格 13.3 降级）。"""

    async def generate(self, system: str, user: str, **kw) -> str:
        return ""

    async def generate_mm(self, system: str, user: str, **kw) -> str:
        return ""


def get_llm(settings: Settings | None = None) -> LLMClient:
    s = settings or get_settings()
    if s.offline_mode or not s.llm_api_key or s.llm_api_key == "sk-xxx":
        return OfflineLLM()
    return OpenAIClient(s)
