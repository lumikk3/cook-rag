"""LLM 客户端（规格书 6.1 / 13）：统一接口，离线用模板兜底，不阻塞。"""
from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from ..common.errors import EUpstream
from ..common.logging import get_logger
from ..common.retry import call_with_timeout
from ..settings import Settings, get_settings

log = get_logger("llm")


class LLMClient(ABC):
    @abstractmethod
    async def generate(self, system: str, user: str, **kw) -> str: ...

    async def aclose(self) -> None:
        """释放底层连接（httpx 连接池等）。默认无资源可关，子类按需覆盖。"""
        return None

    async def generate_mm(self, system: str, user: str, *, image_b64: str = "",
                          mime: str = "image/jpeg", fast: bool = True, **kw) -> str:
        """多模态生成（图片 + 文字）。默认退化成纯文本，保证不支持的 provider 不炸。"""
        if not image_b64:
            return await self.generate(system, user, fast=fast, **kw)
        return ""


class OpenAIClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._model_main = settings.llm_model_main
        self._model_fast = settings.llm_model_fast
        self._http = httpx.AsyncClient(base_url=settings.llm_api_base,
                                       headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                                       timeout=settings.llm_timeout_s)

    async def generate(self, system: str, user: str, *, fast: bool = False, **kw) -> str:
        # 主模型偶发 429/5xx 时先退避重试，再降级到快模型，避免整轮回答直接报 E_UPSTREAM
        import asyncio

        models = [self._model_fast if fast else self._model_main]
        if not fast:
            models.append(self._model_fast)
        last_exc: Exception | None = None
        for model in models:
            # DECISION: 原来这里套了一层 for attempt in range(1)，attempt 恒为 0，
            # 是无效循环；真正的重试路径是下面的模型降级（主模型失败 → 快模型）。
            body = {
                "model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": kw.get("temperature", 0.3),
            }

            async def _call(body: dict = body):
                r = await self._http.post("/chat/completions", json=body)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]

            try:
                # 生成超时来自 app.yaml timeout.llm_s（不再写死 20s）
                text = await call_with_timeout(_call, timeout_s=self.s.llm_timeout_s)
                if text:
                    return text
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                log.warning("llm_generate_retry", model=model, error=str(exc)[:120])
            await asyncio.sleep(0.4)
        raise EUpstream(message=str(last_exc)) from last_exc

    async def aclose(self) -> None:
        """关掉 httpx 连接池；不关的话每个 get_llm() 泄漏一个 AsyncClient。"""
        await self._http.aclose()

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

        return await call_with_timeout(
            _call, timeout_s=float(kw.get("timeout_s", self.s.llm_timeout_s)))


class OfflineLLM(LLMClient):
    """离线模式：不生成自然语言答案，编排器会用模板渲染（规格 13.3 降级）。"""

    async def generate(self, system: str, user: str, **kw) -> str:
        return ""

    async def generate_mm(self, system: str, user: str, **kw) -> str:
        return ""


# ---- 进程内单例：OpenAIClient 内含 httpx.AsyncClient，每次调用都 new 一个会漏连接池 ----
_llm: LLMClient | None = None
_llm_key: tuple | None = None
# 配置变化时被换下来的旧客户端：关闭必须在 async 上下文，同步的 get_llm 只能先攒着
_retired: list[LLMClient] = []


def _llm_cache_key(s: Settings) -> tuple:
    """只取影响客户端行为的配置字段做缓存键。"""
    return (s.offline_mode, s.llm_api_base, s.llm_api_key, s.llm_timeout_s,
            s.llm_model_main, s.llm_model_fast)


def get_llm(settings: Settings | None = None) -> LLMClient:
    global _llm, _llm_key
    s = settings or get_settings()
    key = _llm_cache_key(s)
    # DECISION: get_llm 的调用点都在事件循环线程里同步执行（check 与赋值之间没有 await），
    # 不存在交错，不需要加锁；配置变了才换实例，旧实例挪进 _retired 等 close_llm 统一关。
    if _llm is not None and _llm_key == key:
        return _llm
    if _llm is not None:
        _retired.append(_llm)
    _llm = (OfflineLLM() if (s.offline_mode or not s.llm_api_key
                             or s.llm_api_key == "sk-xxx") else OpenAIClient(s))
    _llm_key = key
    return _llm


async def close_llm() -> None:
    """关闭单例与被替换下来的 LLM 客户端（FastAPI shutdown 钩子调用）。"""
    global _llm, _llm_key
    clients: list[LLMClient] = [c for c in (_llm, *_retired) if c is not None]
    _llm, _llm_key = None, None
    _retired.clear()
    for c in clients:
        try:
            await c.aclose()
        except Exception as exc:  # noqa: BLE001
            log.warning("llm_close_failed", error=str(exc)[:120])
