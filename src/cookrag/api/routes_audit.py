"""审计查询路由：只读自己的审计轨迹；写入由中间件与业务动作完成。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..common.logging import get_trace_id
from ..common.models import Envelope
from ..obs.audit import get_audit_service
from .deps import current_user

router = APIRouter()


@router.get("/audit")
async def list_audit(action: str | None = Query(default=None, max_length=40),
                     result: str | None = Query(default=None, max_length=10),
                     limit: int = Query(default=100, ge=1, le=300),
                     offset: int = Query(default=0, ge=0),
                     user: dict = Depends(current_user)):
    svc = get_audit_service()
    items = await svc.list(user["uid"], action=action, result=result,
                           limit=limit, offset=offset)
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"items": items, "count": len(items), "uid": user["uid"]})


@router.get("/audit/stats")
async def audit_stats(user: dict = Depends(current_user)):
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data=await get_audit_service().stats(user["uid"]))
