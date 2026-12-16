"""多租户（规格 16 / T14）：TENANT_MODE=off 时行为与单租户完全一致。

DECISION: 最小实现——tenant_id 从当前请求账号解析，off 模式强制 default；
Filters.tenant_id 随检索下沉。C 端真正的行级隔离由 JWT 的 user_id 负责
（会话/画像/审计/目录都按 uid 分区），这里只保留检索过滤器的租户标记。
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
