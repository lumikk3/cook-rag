"""请求级身份解析：所有需要登录的接口都从这里拿 uid，禁止再信任 body 里的 user_id。"""
from __future__ import annotations

from fastapi import Header, HTTPException

from ..common.logging import get_logger
from ..security.accounts import get_account_store
from ..security.auth import AuthError, decode_token

log = get_logger("api.deps")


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
    user["uid"] = uid
    return user


async def optional_user(authorization: str | None = Header(default=None)) -> dict | None:
    """匿名也能用的接口（比如公开菜谱图）用它，拿不到身份就返回 None。"""
    token = _bearer(authorization)
    if not token:
        return None
    try:
        payload = decode_token(token, expect="access")
    except AuthError:
        return None
    return await get_account_store().get(payload.get("sub") or "")