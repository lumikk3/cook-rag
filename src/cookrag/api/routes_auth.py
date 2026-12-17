"""认证路由：注册 / 登录 / 续期 / 我的信息 / 匿名认领。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope, ErrorBody
from ..security.accounts import get_account_store
from ..security.auth import (
    ACCESS_TTL_S,
    AuthError,
    check_password,
    check_username,
    create_token,
    decode_token,
)
from ..security.guard import rate_limit_check
from .deps import current_user

router = APIRouter()
log = get_logger("api.auth")


class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=6, max_length=64)
    display_name: str = Field(default="", max_length=24)


class LoginIn(BaseModel):
    username: str = Field(max_length=24)
    password: str = Field(max_length=64)


class RefreshIn(BaseModel):
    refresh_token: str = Field(max_length=2048)


class ClaimIn(BaseModel):
    # 格式由 claim_anon 内部用同一白名单再校验一次（防绕过），这里只限长
    anon_id: str = Field(default="", max_length=64)


def _session_payload(user: dict) -> dict:
    return {
        "token": create_token(user["uid"], user["username"], "access"),
        "refresh_token": create_token(user["uid"], user["username"], "refresh"),
        "expires_in": ACCESS_TTL_S,
        "user": {
            "uid": user["uid"],
            "username": user["username"],
            "display_name": user.get("display_name") or user["username"],
            "created_at": user.get("created_at"),
        },
    }


def _client_ip(request: Request) -> str:
    # 登录/注册是口令爆破的高危入口：按 IP 限流，未登录时没有 uid 可用
    return request.client.host if request.client else "unknown"


@router.post("/auth/register")
async def register(body: RegisterIn, request: Request):
    await rate_limit_check(f"auth:{_client_ip(request)}")
    try:
        username = check_username(body.username)
        password = check_password(body.password)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code=exc.code, message=exc.message))
    try:
        user = await get_account_store().register(username, password, body.display_name)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code=exc.code, message=exc.message))
    log.info("user_registered", uid=user["uid"])
    return Envelope(ok=True, trace_id=get_trace_id(), data=_session_payload(user))


@router.post("/auth/login")
async def login(body: LoginIn, request: Request):
    await rate_limit_check(f"auth:{_client_ip(request)}")
    try:
        user = await get_account_store().login(body.username.strip(), body.password)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code=exc.code, message=exc.message))
    log.info("user_login", uid=user["uid"])
    data = _session_payload(user)
    data["user"]["created_at"] = user.get("created_at")
    return Envelope(ok=True, trace_id=get_trace_id(), data=data)


@router.post("/auth/refresh")
async def refresh(body: RefreshIn, request: Request):
    await rate_limit_check(f"auth:{_client_ip(request)}")
    try:
        payload = decode_token(body.refresh_token, expect="refresh")
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code=exc.code, message=exc.message))
    user = await get_account_store().get(payload.get("sub") or "")
    if not user:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code="E_TOKEN", message="账号不存在"))
    # 停用账号不能用旧 refresh token 续期（与 current_user 的状态校验同口径）
    if (user.get("status") or "active") != "active":
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code="E_DISABLED", message="账号已被停用"))
    return Envelope(ok=True, trace_id=get_trace_id(), data=_session_payload(user))


@router.get("/auth/me")
async def me(user: dict = Depends(current_user)):
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"uid": user["uid"], "username": user["username"],
                          "display_name": user.get("display_name") or user["username"],
                          "created_at": user.get("created_at")})


@router.post("/auth/claim-anon")
async def claim(body: ClaimIn, user: dict = Depends(current_user)):
    """登录前用的匿名 uid 里的口味记忆，登录后认领到账号，避免刚登录就失忆。

    anon_id 由 claim_anon 做严格白名单校验 + 目录归属校验（防路径穿越），
    已被其他账号认领过的编号不会被二次认领。
    """
    try:
        moved = await get_account_store().claim_anon(body.anon_id.strip(), user["uid"])
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code=exc.code, message=exc.message))
    log.info("anon_claimed", uid=user["uid"], moved=moved)
    return Envelope(ok=True, trace_id=get_trace_id(), data={"claim_anon": moved})
