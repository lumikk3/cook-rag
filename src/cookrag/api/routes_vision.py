"""多模态入口（方案 6.7）：POST /v1/vision/search，GET /v1/vision/image/{image_id}。"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope
from ..memory.store import get_session_store
from ..orchestrator.orchestrator import run_chat
from ..security.guard import guard_input, rate_limit_check, redact_pii
from ..settings import get_settings
from ..vision import storage
from ..vision.understand import understand_image
from .deps import current_user

router = APIRouter()
log = get_logger("api.vision")


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


def _cfg() -> dict:
    return get_settings().vision_cfg.get("vision", {})


@router.post("/vision/search")
async def vision_search(file: UploadFile = File(...), text: str = Form(default=""),
                        session_id: str = Form(default="anon"),
                        user_id: str = Form(default="anon"),
                        user: dict = Depends(current_user)):
    from ..common.errors import CookRagError
    from ..tools.vision import vision_prompt_text, vision_to_intent

    cfg = _cfg()
    uid = user["uid"]
    await rate_limit_check(f"vis:{uid}")
    mime = (file.content_type or "").lower()
    allowed = cfg.get("allowed_mime") or ["image/jpeg", "image/png", "image/webp"]
    if mime not in allowed:
        raise CookRagError(message=f"unsupported mime {mime}", code="E_BAD_INPUT",
                           http_status=400,
                           user_message="只支持 jpg / png / webp 图片，换个格式再试试")
    data = await file.read()
    try:
        saved = storage.save_upload(data)
    except ValueError as exc:
        raise CookRagError(message=str(exc), code="E_BAD_INPUT", http_status=400,
                           user_message=str(exc)) from exc

    vr = await understand_image(saved["path"])
    clean_text = redact_pii(guard_input(text or "视觉检索"))

    # 越界直接删文件，不留原图（方案 6.8）
    if vr.tier == "off_scope":
        storage.delete(saved["image_id"])
        return _refuse(vr.notes)

    intent = vision_to_intent(vr, text)
    pre_trace = [{"span": "vision_encode", "data": {"image_id": saved["image_id"],
                                                   "bytes": saved["bytes"],
                                                   "width": saved["width"],
                                                   "height": saved["height"]}},
                 {"span": "vision_decide", "data": vr.to_trace()}]

    async def gen() -> AsyncIterator[str]:
        store = get_session_store()
        await store.append(session_id, "user", f"[图片] {clean_text}")
        yield _sse({"event": "image", "data": {
            "image_id": saved["image_id"],
            "thumb_url": f"/v1/vision/image/{saved['image_id']}",
            "vision": vr.to_trace(), "hint": vision_prompt_text(vr, text)},
            "trace_id": get_trace_id()})
        parts: list[str] = []
        async for ev in run_chat(clean_text, session_id, emit_trace=True,
                                 user_id=uid, pre_intent=intent, pre_trace=pre_trace):
            if ev.get("event") == "delta":
                parts.append(ev.get("data", {}).get("text", "") or "")
            yield _sse(ev)
        if parts:
            await store.append(session_id, "assistant", "".join(parts))

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@router.post("/vision/analyze")
async def vision_analyze(file: UploadFile = File(...), text: str = Form(default=""),
                         user: dict = Depends(current_user)):
    """只识别不定论：给前端做「先看图再决定问什么」的预检。"""
    from ..common.errors import CookRagError

    data = await file.read()
    try:
        saved = storage.save_upload(data)
    except ValueError as exc:
        raise CookRagError(message=str(exc), code="E_BAD_INPUT", http_status=400,
                           user_message=str(exc)) from exc
    vr = await understand_image(saved["path"])
    if vr.tier == "off_scope":
        storage.delete(saved["image_id"])
    return Envelope(ok=True, data={"image_id": saved["image_id"],
                                   "thumb_url": f"/v1/vision/image/{saved['image_id']}",
                                   "vision": vr.to_trace(),
                                   "ingredients": vr.ingredients,
                                   "tier": vr.tier}, trace_id=get_trace_id())


@router.get("/vision/image/{image_id}")
async def vision_image(image_id: str, thumb: bool = True):
    from ..common.errors import CookRagError

    p = storage.resolve(image_id, thumb=thumb) or storage.resolve(image_id, thumb=False)
    if not p:
        raise CookRagError(message=f"image {image_id} not found", code="E_NOT_FOUND",
                           http_status=404, user_message="这张图已经过期清掉了")
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})


@router.get("/vision/status")
async def vision_status():
    from ..vision.encoder import get_encoder

    enc = get_encoder()
    return Envelope(ok=True, data={"available": bool(enc.available),
                                   "encoder": getattr(enc, "name", "unknown"),
                                   "vlm_send": bool(_cfg().get("send_image_to_vlm", True))},
                    trace_id=get_trace_id())


def _refuse(notes: list[str]):
    from ..common.errors import CookRagError

    raise CookRagError(message="off-scope image", code="E_REFUSED", http_status=422,
                       user_message="这张图不是菜品照片（或含人物），我不方便识别。"
                                    "换个拍到菜的图再试？")