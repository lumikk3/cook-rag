"""口味画像路由（P2 双区）：我说了才算 / 猜猜是什么。

* `origin=manual`：用户在「我说了才算」里自己填的，永远参与过滤；
* `origin=inferred`：系统从对话里猜的，默认 pending，用户在页面上 accept 之后才生效。
身份一律取自登录令牌，不再接受 query/body 里的 user_id。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope, ErrorBody
from ..memory.consolidate import consolidate
from ..memory.profile import UNBAN_HITS, get_profile_store, mute_expired
from ..security.guard import rate_limit_check
from .deps import current_user

router = APIRouter()
log = get_logger("api.profile")


class ProfileItemIn(BaseModel):
    kind: str = Field(default="dislike", max_length=20)
    value: str = Field(max_length=20)
    confidence: float | None = None


class ProfileSaveIn(BaseModel):
    items: list[ProfileItemIn] = Field(default_factory=list)
    source: str = "manual"


class DecideIn(BaseModel):
    item_id: int
    # revive = 撤回上一次表态（否掉的回到待确认、采信的退回待确认）
    # unban = 解除叫停并采信；dismiss_unban = 只是这次想吃；keep_mute = 继续叫停
    action: str = Field(
        pattern="^(accept|reject|mute|revive|unban|dismiss_unban|keep_mute)$")


@router.get("/profile")
async def get_profile(view: str = Query(default="all", pattern="^(all|manual|inferred)$"),
                      user: dict = Depends(current_user)):
    uid = user["uid"]
    store = get_profile_store()
    items = await store.list_items(uid, view=None if view == "all" else view)
    manual = [i for i in items if (i.get("origin") or "manual") == "manual"]
    inferred = [i for i in items if i.get("origin") == "inferred"]
    # DECISION: pending 只认 status='pending'。原先写成 status != 'active'，把
    # rejected/muted 也算进「待你确认」，用户点「才不是」后卡片还留在原地。
    pending = [i for i in inferred if (i.get("status") or "pending") == "pending"]
    rejected = [i for i in inferred if i.get("status") == "rejected"]
    muted = [i for i in inferred if i.get("status") == "muted"]
    # 叫停之后又被提到够多次：给一张「要解除吗」的确认卡，不自动恢复
    unban = [i for i in muted
             if int(i.get("mute_hits") or 0) >= UNBAN_HITS and not mute_expired(i)]
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "uid": uid,
        "user_id": uid,
        "view": view,
        "items": items,
        "count": len(items),
        "manual": manual,
        "inferred": inferred,
        "rejected": rejected,
        "muted": muted,
        "unban_suggestions": unban,
        "stats": {"manual": len(manual), "inferred": len(inferred), "pending": len(pending),
                  "rejected": len(rejected), "muted": len(muted), "unban": len(unban)},
    })


@router.post("/profile")
async def save_profile(body: ProfileSaveIn, user: dict = Depends(current_user)):
    uid = user["uid"]
    items = [i.model_dump() for i in body.items]
    written = await get_profile_store().upsert_items(
        uid, items, source="manual", evidence="用户手动填写",
        origin="manual", status="active")
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"uid": uid, "written": written})


@router.post("/profile/decide")
async def decide(body: DecideIn, user: dict = Depends(current_user)):
    """对系统猜的条目表态；accept 之后它就和手动条目一样参与过滤。"""
    row = await get_profile_store().decide(user["uid"], body.item_id, body.action)
    if row is None:
        return Envelope(ok=False, trace_id=get_trace_id(),
                        error=ErrorBody(code="E_NOT_FOUND", message="这条口味不存在"))
    return Envelope(ok=True, trace_id=get_trace_id(), data={"item": row, "action": body.action})


@router.post("/profile/consolidate")
async def consolidate_profile(user: dict = Depends(current_user)):
    """跨会话归纳：读最近几个会话里的用户原话，产出待确认的推测条目。"""
    # 每次都会调 LLM，纳入与聊天同一套限流，防止刷接口烧配额
    await rate_limit_check(user["uid"])
    result = await consolidate(user["uid"])
    items = await get_profile_store().list_items(user["uid"], view="inferred")
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={**result, "inferred": items})


@router.delete("/profile/item/{item_id}")
async def delete_profile_item(item_id: int, user: dict = Depends(current_user)):
    ok = await get_profile_store().delete_item(user["uid"], item_id)
    return Envelope(ok=ok, trace_id=get_trace_id(), data={"deleted": item_id})


@router.post("/profile/forget")
async def forget_profile(value: str | None = Query(default=None),
                         view: str = Query(default="all", pattern="^(all|manual|inferred)$"),
                         user: dict = Depends(current_user)):
    n = await get_profile_store().forget(user["uid"], value, view=view)
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"removed": n, "value": value, "view": view})


@router.post("/profile/decay")
async def decay_profile(user: dict = Depends(current_user)):
    n = await get_profile_store().decay(user["uid"])
    return Envelope(ok=True, trace_id=get_trace_id(), data={"expired": n})
