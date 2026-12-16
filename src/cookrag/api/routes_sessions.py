"""会话存档路由：按登录用户隔离的会话列表 / 快照读写 / 删除。"""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope, ErrorBody
from ..security.accounts import get_session_archive, tenant_dir
from .deps import current_user

router = APIRouter()
log = get_logger("api.sessions")

_SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionSaveIn(BaseModel):
    title: str = Field(default="新会话", max_length=60)
    messages: list[dict] = Field(default_factory=list, max_length=400)


def _bad(msg: str, code: str = "E_SESSION") -> Envelope:
    return Envelope(ok=False, trace_id=get_trace_id(),
                    error=ErrorBody(code=code, message=msg))


@router.get("/sessions")
async def list_sessions(user: dict = Depends(current_user)):
    items = await get_session_archive().list(user["uid"])
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"count": len(items), "items": items})


@router.get("/sessions/{sid}")
async def get_session(sid: str, user: dict = Depends(current_user)):
    if not _SID_RE.match(sid):
        return _bad("会话编号不合法")
    snap = await get_session_archive().get(user["uid"], sid)
    if snap is None:
        return _bad("会话不存在或不属于当前账号", "E_NOT_FOUND")
    return Envelope(ok=True, trace_id=get_trace_id(), data=snap)


@router.put("/sessions/{sid}")
async def save_session(sid: str, body: SessionSaveIn, user: dict = Depends(current_user)):
    if not _SID_RE.match(sid):
        return _bad("会话编号不合法")
    out = await get_session_archive().save(user["uid"], sid, body.title, body.messages)
    return Envelope(ok=True, trace_id=get_trace_id(), data=out)


@router.delete("/sessions/{sid}")
async def delete_session(sid: str, user: dict = Depends(current_user)):
    if not _SID_RE.match(sid):
        return _bad("会话编号不合法")
    ok = await get_session_archive().delete(user["uid"], sid)
    return Envelope(ok=ok, trace_id=get_trace_id(), data={"deleted": sid, "ok": ok})


@router.get("/me/overview")
async def overview(user: dict = Depends(current_user)):
    """给「我的」面板用：这个账号在磁盘上占了多少东西、都有哪些目录。"""
    root = tenant_dir(user["uid"])
    files: dict[str, int] = {}
    for sub in ("sessions", "audit", "exports"):
        d = root / sub
        files[sub] = len(list(d.glob("*"))) if d.is_dir() else 0
    # DECISION: 原先返回 tenant_path（data/tenants 的绝对路径，含主机目录结构），
    # 属内部信息泄露；只回业务字段（uid / 各目录文件数）。
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "uid": user["uid"],
        "username": user["username"],
        "files": files,
    })
