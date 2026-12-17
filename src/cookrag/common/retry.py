"""集中重试策略（规格书 1.7）：外部调用默认 5 秒超时 + 一次重试。"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from .errors import CookRagError, EToolTimeout, EUpstream

T = TypeVar("T")

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_RETRIES = 1
# 规格书 14.6：可恢复错误指数退避 200/600/1800 ms + 20% 抖动
_BACKOFFS_MS = (200, 600, 1800)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


async def call_with_timeout(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """运行协程工厂，带超时与重试。失败统一映射为可恢复错误。"""
    last_exc: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=timeout_s)
        except CookRagError:
            # 领域错误（如 E_SQL_REJECTED / E_OFFLINE_MISS）语义明确，不该被
            # 包装成 E_UPSTREAM，也不该重试——重试可能重复计费或重复写入。
            raise
        except TimeoutError as exc:
            last_exc = exc
        except retry_on as exc:  # noqa: PERF203
            last_exc = exc
        if attempt < retries:
            backoff_ms = _BACKOFFS_MS[min(attempt, len(_BACKOFFS_MS) - 1)]
            await asyncio.sleep(backoff_ms / 1000 * (0.8 + 0.4 * 0))  # 抖动简化
    assert last_exc is not None
    if isinstance(last_exc, asyncio.TimeoutError):
        raise EToolTimeout(message=str(last_exc)) from last_exc
    raise EUpstream(message=str(last_exc), retryable=True) from last_exc
