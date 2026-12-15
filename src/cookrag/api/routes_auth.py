"""认证路由：注册 / 登录 / 续期 / 我的信息 / 匿名认领。"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope
from ..security.accounts import get_account_store
from ..security.auth import (
    ACCESS_TTL_S,
    AuthError,
    check_password,
    check_username,
    create_token,
    decode_token,
)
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
    anon_id: str = Field(default="", max_length=40)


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


@router.post("/auth/register")
async def register(body: RegisterIn):
    try:
        username = check_username(body.username)
        password = check_password(body.password)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error={"code": exc.code, "message": exc.message, "retryable": False})
    try:
        user = await get_account_store().register(username, password, body.display_name)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error={"code": exc.code, "message": exc.message, "retryable": False})
    log.info("user_registered", uid=user["uid"])
    return Envelope(ok=True, trace_id=get_trace_id(), data=_session_payload(user))


@router.post("/auth/login")
async def login(body: LoginIn):
    try:
        user = await get_account_store().login(body.username.strip(), body.password)
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error={"code": exc.code, "message": exc.message, "retryable": False})
    log.info("user_login", uid=user["uid"])
    data = _session_payload(user)
    data["user"]["created_at"] = user.get("created_at")
    return Envelope(ok=True, trace_id=get_trace_id(), data=data)


@router.post("/auth/refresh")
async def refresh(body: RefreshIn):
    try:
        payload = decode_token(body.refresh_token, expect="refresh")
    except AuthError as exc:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error={"code": exc.code, "message": exc.message, "retryable": False})
    user = await get_account_store().get(payload.get("sub") or "")
    if not user:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error={"code": "E_TOKEN", "message": "账号不存在", "retryable": False})
    return Envelope(ok=True, trace_id=get_trace_id(), data=_session_payload(user))


@router.get("/auth/me")
async def me(user: dict = Depends(current_user)):
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"uid": user["uid"], "username": user["username"],
                          "display_name": user.get("display_name") or user["username"],
                          "created_at": user.get("created_at")})


@router.post("/auth/claim-anon")
async def claim(body: ClaimIn, user: dict = Depends(current_user)):
    """登录前用的匿名 uid 里的口味记忆，登录后认领到账号，避免刚登录就失忆。"""
    moved = await get_account_store().claim_anon(body.anon_id.strip(), user["uid"])
    log.info("anon_claimed", uid=user["uid"], moved=moved)
    return Envelope(ok=True, trace_id=get_trace_id(), data={"claim_anon": moved})