"""今天吃什么路由：题库 + 掷骰子（随机推荐）。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope
from ..meal import spin as spin_service
from ..memory.profile import get_profile_store
from ..obs.audit import get_audit_service
from .deps import current_user

router = APIRouter()
log = get_logger("api.spin")


class SpinIn(BaseModel):
    answers: dict[str, str] = Field(default_factory=dict)
    # 同一会话内同样的答案要给出同样的三道菜：用 session_id 定随机种子
    session_id: str = Field(default="", max_length=80)
    # 「再掷一把」时上一批已展示的 dish_id，服务端尽量避开
    exclude_ids: list[str] = Field(default_factory=list, max_length=20)


@router.get("/meal-spin/questions")
async def get_questions(user: dict = Depends(current_user)):
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "questions": spin_service.questions(),
        "ids": spin_service.question_ids(),
        "picks": 3,
    })


@router.post("/meal-spin/spin")
async def do_spin(body: SpinIn, request: Request, user: dict = Depends(current_user)):
    answers = {k: str(v)[:20] for k, v in (body.answers or {}).items()
               if k in spin_service.question_ids()}
    exclude_ids = [str(x)[:120] for x in (body.exclude_ids or []) if x][:20]
    session_id = (body.session_id or "").strip()[:80]
    store = get_profile_store()
    await store.expire_mutes(user["uid"])
    prof = await store.list_items(user["uid"])
    out = await spin_service.spin(answers, prof, exclude_ids=exclude_ids,
                                  session_id=session_id)
    await get_audit_service().record(
        uid=user["uid"], action="meal.spin", target=",".join(d["dish_id"] for d in out["dishes"]),
        result="ok", status_code=200, ip=request.client.host if request.client else "",
        ua=request.headers.get("user-agent", ""), trace_id=get_trace_id(),
        detail={"answers": answers, "dice": out["dice"], "session_id": session_id,
                "excluded": out["excluded"], "pool_size": out["pool_size"],
                "exclude_ids": exclude_ids,
                "avoided_previous": out["avoided_previous"],
                "repeat_relaxed": out["repeat_relaxed"]},
    )
    return Envelope(ok=True, trace_id=get_trace_id(), data=out)
