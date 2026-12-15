"""统一异常体系（规格书 1.7 / 5.1）。所有异常继承 CookRagError。"""
from __future__ import annotations

from typing import Any


class CookRagError(Exception):
    """项目根异常，带 code / retryable / user_message 三个字段。"""

    code: str = "E_INTERNAL"
    http_status: int = 500
    retryable: bool = False
    user_message: str = "服务内部错误，请稍后重试"

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        user_message: str | None = None,
        http_status: int | None = None,
        detail: Any = None,
    ) -> None:
        super().__init__(message or self.user_message)
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        if user_message is not None:
            self.user_message = user_message
        if http_status is not None:
            self.http_status = http_status
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.user_message,
            "retryable": self.retryable,
        }


# ---- 具体错误码（规格书 5.1，HTTP 与 code 同时表达语义）----
class EAuth(CookRagError):
    code = "E_AUTH"
    http_status = 401
    user_message = "认证失败，请重新登录"


class EForbidden(CookRagError):
    code = "E_FORBIDDEN"
    http_status = 403
    user_message = "无权访问该知识分区"


class EInputTooLong(CookRagError):
    code = "E_INPUT_TOO_LONG"
    http_status = 413
    user_message = "输入过长，请精简后重试"


class EInjection(CookRagError):
    code = "E_INJECTION"
    http_status = 400
    user_message = "请求未通过安全校验"


class ERateLimit(CookRagError):
    code = "E_RATE_LIMIT"
    http_status = 429
    retryable = True
    user_message = "请求过于频繁，请稍后再试"


class EQuota(CookRagError):
    code = "E_QUOTA"
    http_status = 429
    user_message = "本月额度已用完"


class EToolTimeout(CookRagError):
    code = "E_TOOL_TIMEOUT"
    http_status = 504
    retryable = True
    user_message = "工具执行超时，请稍后重试"


class EUpstream(CookRagError):
    code = "E_UPSTREAM"
    http_status = 503
    retryable = True
    user_message = "模型服务暂时不可用"


class EModeration(CookRagError):
    code = "E_MODERATION"
    http_status = 400
    user_message = "内容未通过审核"


class EWebUnavailable(CookRagError):
    code = "E_WEB_UNAVAILABLE"
    http_status = 503
    retryable = True
    user_message = "联网检索不可用，已返回本地结果"


class ESQLRejected(CookRagError):
    code = "E_SQL_REJECTED"
    http_status = 400
    user_message = "不支持该查询类型"


class EOfflineMiss(CookRagError):
    code = "E_OFFLINE_MISS"
    http_status = 503
    retryable = False
    user_message = "离线模式未命中录制响应"


class EInternal(CookRagError):
    code = "E_INTERNAL"
    http_status = 500
    user_message = "服务内部错误，请稍后重试"


ERROR_BY_CODE: dict[str, type[CookRagError]] = {
    cls.code: cls
    for cls in [
        EAuth, EForbidden, EInputTooLong, EInjection, ERateLimit, EQuota,
        EToolTimeout, EUpstream, EModeration, EWebUnavailable, ESQLRejected,
        EOfflineMiss, EInternal,
    ]
}
