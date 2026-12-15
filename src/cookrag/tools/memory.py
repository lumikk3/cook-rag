"""记忆写入工具（规格书 5.4 / T9）：把用户偏好存到 Redis 用户画像。"""
from __future__ import annotations

from ..common.logging import get_logger
from ..common.models import ToolResult
from ..settings import get_settings
from .registry import Tool

log = get_logger("tools.memory")


class WriteMemoryTool(Tool):
    name = "write_memory"
    description = "记录用户饮食偏好/忌口，供后续对话过滤使用。"

    async def run(self, user_id: str, key: str, value: str) -> ToolResult:
        s = get_settings()
        try:
            from redis.asyncio import Redis
            r = Redis.from_url(s.redis_url)
            await r.hset(f"profile:{user_id}", key, value)
            await r.aclose()
            return ToolResult(ok=True, data={"user_id": user_id, key: value})
        except Exception as exc:  # noqa: BLE001
            log.warning("write_memory_failed_degraded", error=str(exc))
            return ToolResult(ok=False, error_type="E_MEMORY", message="记忆服务不可用，已降级",
                              retryable=True)
