"""聊天路由（规格书 5.2 / T8）：POST /v1/chat SSE，GET /v1/dishes/{id}，GET /v1/dishes/complete。"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..common.logging import get_logger, get_trace_id
from ..common.models import ChatRequest, Envelope
from ..memory.store import get_session_store
from ..orchestrator.orchestrator import run_chat
from ..security.guard import guard_input, rate_limit_check, redact_pii
from ..tools.recipe import _load_recipes
from .deps import current_user, resolve_session_id

router = APIRouter()
log = get_logger("api.chat")


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    degraded: bool
    # 服务端未收到 session_id 时会生成一个，回传给客户端便于后续续聊
    session_id: str | None = None


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


# 流式切片：答案由模板一次性渲染（不是模型逐字生成），这里按小块下发，
# 让前端有逐字出现的观感，而不是等十几秒后整段弹出。
_CHUNK_SIZE = 36
_CHUNK_GAP_S = 0.018


def _split_text(text: str, size: int = _CHUNK_SIZE) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


async def _run_events(cleaned: str, uid: str, sid: str,
                      chunk_text: bool = False,
                      mode: str | None = None) -> AsyncIterator[dict]:
    """sid 由入口统一计算（resolve_session_id）：写 store、跑编排、读历史用的必须是同一个。

    DECISION: 原先写入用 `req.session_id or "anon"`、run_chat 却传原始值，
    导致 (a) 匿名消息全混进共享 "anon" 键 (b) None 时多轮上下文直接读空
    (c) 知道他人 sid 就能读写其上下文。现在三处同源，且 store 按 uid 分桶。
    """
    store = get_session_store()
    await store.append(sid, "user", cleaned, uid=uid)
    # 生成的 sid 通过 SSE 回传（前端未接该事件也无害，比现状好）
    yield {"event": "session", "data": {"session_id": sid},
           "trace_id": get_trace_id(), "ts_ms": 0}
    answer_parts: list[str] = []
    async for ev in run_chat(cleaned, sid, emit_trace=True, user_id=uid, mode=mode):
        if ev.get("event") == "delta":
            text = ev.get("data", {}).get("text", "") or ""
            answer_parts.append(text)
            if chunk_text and len(text) > _CHUNK_SIZE:
                for piece in _split_text(text):
                    yield {"event": "delta", "data": {"text": piece},
                           "trace_id": ev.get("trace_id"),
                           "ts_ms": ev.get("ts_ms")}
                    await asyncio.sleep(_CHUNK_GAP_S)
                continue
        yield ev
    if answer_parts:
        await store.append(sid, "assistant", "".join(answer_parts), uid=uid)


async def _sse_with_ping(events: AsyncIterator[dict],
                         interval: float) -> AsyncIterator[str]:
    """把事件流转成 SSE 文本；长时间无事件（如等大模型）按 sse.ping_interval_s 发注释心跳。

    SSE 注释行（`: ping`）不会被 EventSource 当消息派发，但能防止代理/浏览器判定连接空闲断开。
    """
    q: asyncio.Queue = asyncio.Queue()

    async def _pump() -> None:
        try:
            async for ev in events:
                await q.put(("ev", ev))
        finally:
            await q.put(("done", None))

    task = asyncio.create_task(_pump())
    try:
        while True:
            try:
                kind, item = await asyncio.wait_for(q.get(), timeout=max(1.0, interval))
            except TimeoutError:
                yield ": ping\n\n"
                continue
            if kind == "done":
                break
            yield _sse(item)
    finally:
        task.cancel()


@router.post("/chat")
async def chat(req: ChatRequest, user: dict = Depends(current_user)):
    # 身份只认令牌：body 里的 user_id 一律忽略，避免伪造别人的画像
    uid = user["uid"]
    # 安全守卫前置：失败由全局 CookRagError handler 转成 Envelope（规格 T11）
    await rate_limit_check(uid)
    # 统一算 sid：未声明就生成，声明了校验格式 + 归属（不匹配 403）
    sid = await resolve_session_id(req.session_id, uid)
    cleaned = redact_pii(guard_input(req.message))

    if req.stream:
        from ..settings import get_settings

        async def gen() -> AsyncIterator[str]:
            async for chunk in _sse_with_ping(
                    _run_events(cleaned, uid, sid, chunk_text=True, mode=req.mode),
                    get_settings().sse_ping_interval_s):
                yield chunk
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})
    # 非流式：收集事件拼成单次响应
    answer_parts: list[str] = []
    citations: list[dict] = []
    degraded = False
    async for ev in _run_events(cleaned, uid, sid, mode=req.mode):
        if ev.get("event") == "session":
            sid = (ev.get("data") or {}).get("session_id") or sid
        elif ev.get("event") == "delta":
            answer_parts.append(ev["data"].get("text", ""))
        elif ev.get("event") == "citation":
            citations = ev["data"].get("citations", [])
        elif ev.get("event") == "done":
            degraded = bool(ev["data"].get("degraded"))
        elif ev.get("event") == "error":
            return Envelope(ok=False, error=ev["data"],  # type: ignore[return-value]
                            trace_id=ev.get("trace_id", get_trace_id()))
    return Envelope(ok=True, data=ChatResponse(answer="".join(answer_parts),
                                               citations=citations, degraded=degraded,
                                               session_id=sid).model_dump(),
                    trace_id=get_trace_id(), degraded=degraded)


@router.get("/dishes/complete")
async def complete(q: str = Query(default="", max_length=30)):
    recipes = _load_recipes()
    q = q.strip()
    if not q:
        items = sorted({r["display_name"] for r in recipes.values()})[:10]
    else:
        items = sorted({r["display_name"] for r in recipes.values() if q in r["display_name"]})[:10]
    return Envelope(ok=True, data={"query": q, "items": items}, trace_id=get_trace_id())


@router.get("/dishes")
async def list_dishes(name: str = Query(default="", max_length=30)):
    """按菜名查 dish_id 列表；同名多版本全部返回（规格 3.3 陷阱）。"""
    recipes = list(_load_recipes().values())
    if name:
        recipes = [r for r in recipes if name in r["display_name"] or name == r["name"]]
    out = [{"dish_id": r["dish_id"], "name": r["display_name"], "category": r["category"]}
           for r in recipes[:50]]
    return Envelope(ok=True, data={"count": len(out), "items": out}, trace_id=get_trace_id())


@router.get("/dishes/{dish_id:path}")
async def get_dish(dish_id: str):
    from ..common.errors import CookRagError
    recipes = _load_recipes()
    r = recipes.get(dish_id)
    if not r:
        raise CookRagError(message=f"未找到 dish_id={dish_id}", code="E_NOT_FOUND",
                           http_status=404, user_message="未找到这道菜，请先搜索获取 dish_id")
    return Envelope(ok=True, data=r, trace_id=get_trace_id())
