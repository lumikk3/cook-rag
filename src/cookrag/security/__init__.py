"""安全包（规格书 T11 / 14）：输入校验、注入检测、PII 脱敏、限流。"""
from .guard import guard_input, rate_limit_check, redact_pii  # noqa: F401
