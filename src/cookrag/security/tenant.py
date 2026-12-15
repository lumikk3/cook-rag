"""多租户（规格 16 / T14）：TENANT_MODE=off 时行为与单租户完全一致。

DECISION: 最小实现——tenant_id 从请求头 X-Tenant-Id 取，off 模式强制 default；
Filters.tenant_id 随检索下沉。配置热更新走 Redis pub/sub（预留 subscribe 接口）。
"""
from __future__ import annotations

from ..common.models import Filters
from ..settings import get_settings

DEFAULT_TENANT = "default"


def resolve_tenant(header_value: str | None = None) -> str:
    """根据运行模式解析租户；off 模式恒为 default（单租户回归保证）。"""
    s = get_settings()
    if s.tenant_mode == "off":
        return DEFAULT_TENANT
    return header_value or DEFAULT_TENANT


def apply_tenant(filters: Filters, tenant_id: str) -> Filters:
    """把租户注入过滤器；off 模式下 tenant_id 始终是 default，不改变结果。"""
    filters.tenant_id = tenant_id
    return filters


def is_isolated(tenant_a: str, tenant_b: str) -> bool:
    """两租户数据是否互相不可见（不同租户即隔离）。"""
    return tenant_a != tenant_b


async def subscribe_config_updates(callback) -> None:
    """配置热更新订阅（预留）：off 模式下空操作。"""
    s = get_settings()
    if s.tenant_mode == "off":
        return
    try:
        import redis.asyncio as redis
        r = redis.from_url(s.redis_url)
        async with r.pubsub() as ps:
            await ps.subscribe("cookrag:tenant_config")
            async for msg in ps.listen():
                if msg.get("type") == "message":
                    await callback(msg.get("data"))
    except Exception:  # noqa: BLE001
        # Redis 不可用时不阻断主流程
        return
