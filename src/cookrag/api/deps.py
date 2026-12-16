"""请求级身份解析：所有需要登录的接口都从这里拿 uid，禁止再信任 body 里的 user_id。"""
from __future__ import annotations

import re
import uuid

from fastapi import Header, HTTPException

from ..common.logging import get_logger
from ..security.accounts import get_account_store, get_session_archive
from ..security.auth import AuthError, decode_token

log = get_logger("api.deps")

# 会话编号白名单：拒绝 `.`/`..`/斜杠等一切可用于路径穿越或键注入的字符
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _bearer(authorization: str | None) -> str:
    raw = (authorization or "").strip()
    if raw.lower().startswith("bearer "):
        return raw[7:].strip()
    return ""


async def current_user(authorization: str | None = Header(default=None)) -> dict:
    token = _bearer(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="需要先登录",
                            headers={"x-auth-required": "1"})
    try:
        payload = decode_token(token, expect="access")
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=exc.message,
                            headers={"x-auth-required": "1"}) from exc
    uid = payload.get("sub") or ""
    user = await get_account_store().get(uid)
    if not user:
        raise HTTPException(status_code=401, detail="账号不存在或已注销",
                            headers={"x-auth-required": "1"})
    # DECISION: 令牌 access TTL 有 12 小时，停用账号的旧令牌不能继续用，必须每次校验状态
    if (user.get("status") or "active") != "active":
        raise HTTPException(status_code=401, detail="账号已停用",
                            headers={"x-auth-required": "1"})
    user["uid"] = uid
    return user


async def optional_user(authorization: str | None = Header(default=None)) -> dict | None:
    """带 Authorization 就按 current_user 解析；没带返回 None。

    给 `<img>` 这类无法携带请求头的场景用（图片走签名 query token 兜底）；
    带了但无效/过期的令牌仍然 401，不静默降级。
    """
    if not _bearer(authorization):
        return None
    return await current_user(authorization)


async def resolve_session_id(declared: str | None, uid: str) -> str:
    """统一计算本次请求的 sid：未声明就生成，声明了就校验格式与归属。

    DECISION: 归属校验是纵深防御——存储层已按 uid 分桶（session:{uid}:{sid}），
    即便拿到他人 sid 也读不到其上下文；这里再拦一层，避免把别人的 sid 当自己的
    会话写进存档（chat_session 主键是 (user_id, id)，错 sid 会静默串会话）。
    """
    sid = (declared or "").strip()
    if not sid:
        return uuid.uuid4().hex
    if not _SID_RE.match(sid):
        raise HTTPException(status_code=400, detail="会话编号不合法")
    foreign = await get_session_archive().foreign_owner(sid, uid)
    if foreign:
        log.warning("session_sid_foreign_rejected", sid=sid[:16], uid=uid, owner=foreign)
        raise HTTPException(status_code=403, detail="会话不属于当前账号")
    return sid
