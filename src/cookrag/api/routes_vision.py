"""多模态入口（方案 6.7）：POST /v1/vision/search，GET /v1/vision/image/{image_id}。"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope
from ..memory.store import get_session_store
from ..orchestrator.orchestrator import run_chat
from ..security.guard import guard_input, rate_limit_check, redact_pii
from ..settings import get_settings
from ..vision import storage
from ..vision.understand import understand_image
from .deps import current_user, optional_user, resolve_session_id

router = APIRouter()
log = get_logger("api.vision")


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


def _cfg() -> dict:
    return get_settings().vision_cfg.get("vision", {})


# ---------------- 图片归属与签名访问 ----------------
# DECISION: vision/storage.py 不在本次可改清单内（不存 uid），归属元数据由 API 层
# 写成 {image_id}.owner 旁挂文件；旧图没有归属标记一律按「已过期」拒绝，不猜归属。
def _owner_path(image_id: str) -> Path:
    return storage.upload_dir() / f"{image_id}.owner"


def set_image_owner(image_id: str, uid: str) -> None:
    try:
        _owner_path(image_id).write_text(uid, encoding="utf-8")
        _prune_orphan_owners()
    except OSError as exc:  # 写失败不该让上传接口 500，读侧会按无归属拒绝
        log.warning("image_owner_write_failed", error=str(exc)[:120])


def get_image_owner(image_id: str) -> str | None:
    try:
        p = _owner_path(image_id)
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def delete_image_owner(image_id: str) -> None:
    try:
        _owner_path(image_id).unlink(missing_ok=True)
    except OSError:
        pass


def _prune_orphan_owners() -> None:
    """图片被 TTL 清掉后顺手清归属标记（storage.cleanup 只管 up_*.jpg）。"""
    try:
        d = storage.upload_dir()
        for p in d.glob("up_*.owner"):
            if not p.with_suffix(".jpg").is_file():
                p.unlink(missing_ok=True)
    except OSError:
        pass


def _image_token_ttl_s() -> int:
    # 与图片 TTL 对齐：签名过期但图还在，历史消息里的缩略图会白瞎
    hours = float(_cfg().get("ttl_hours", 24) or 24)
    return max(300, int(hours * 3600))


def _image_sig(image_id: str, uid: str, exp: int) -> str:
    secret = (get_settings().jwt_secret or "change-me").encode("utf-8")
    msg = f"{image_id}:{uid}:{exp}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()[:32]


def issue_image_token(image_id: str, uid: str) -> str:
    """短时效签名 token：{uid}.{exp}.{sig}，拼进 thumb_url 供 <img> 直接取图。"""
    exp = int(time.time()) + _image_token_ttl_s()
    return f"{uid}.{exp}.{_image_sig(image_id, uid, exp)}"


def _verify_image_token(image_id: str, token: str) -> str | None:
    try:
        uid, exp_s, sig = (token or "").split(".", 2)
        exp = int(exp_s)
    except (ValueError, AttributeError):
        return None
    if exp < int(time.time()):
        return None
    if not hmac.compare_digest(sig, _image_sig(image_id, uid, exp)):
        return None
    return uid or None


@router.post("/vision/search")
async def vision_search(file: UploadFile = File(...), text: str = Form(default=""),
                        session_id: str = Form(default=""),
                        user: dict = Depends(current_user)):
    from ..common.errors import CookRagError
    from ..tools.vision import vision_prompt_text, vision_to_intent

    cfg = _cfg()
    # DECISION: 旧客户端 form 里带的 user_id 一律忽略（FastAPI 会丢弃未声明字段），
    # 身份只认令牌
    uid = user["uid"]
    await rate_limit_check(f"vis:{uid}")
    # 与 /chat 同口径：统一算 sid（生成或校验归属），写 store / 跑编排用同一个
    sid = await resolve_session_id(session_id, uid)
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
    set_image_owner(saved["image_id"], uid)

    vr = await understand_image(saved["path"])
    clean_text = redact_pii(guard_input(text or "视觉检索"))

    # 越界直接删文件，不留原图（方案 6.8）
    if vr.tier == "off_scope":
        storage.delete(saved["image_id"])
        delete_image_owner(saved["image_id"])
        return _refuse(vr.notes)

    intent = vision_to_intent(vr, text)
    pre_trace = [{"span": "vision_encode", "data": {"image_id": saved["image_id"],
                                                   "bytes": saved["bytes"],
                                                   "width": saved["width"],
                                                   "height": saved["height"]}},
                 {"span": "vision_decide", "data": vr.to_trace()}]
    # <img> 带不了 Authorization，thumb_url 直接内嵌短时效签名 token
    thumb_url = (f"/v1/vision/image/{saved['image_id']}"
                 f"?token={issue_image_token(saved['image_id'], uid)}")

    async def gen() -> AsyncIterator[str]:
        store = get_session_store()
        await store.append(sid, "user", f"[图片] {clean_text}", uid=uid)
        # 生成的 sid 先回传，前端未接该事件也无害
        yield _sse({"event": "session", "data": {"session_id": sid},
                    "trace_id": get_trace_id()})
        yield _sse({"event": "image", "data": {
            "image_id": saved["image_id"],
            "thumb_url": thumb_url,
            "vision": vr.to_trace(), "hint": vision_prompt_text(vr, text)},
            "trace_id": get_trace_id()})
        parts: list[str] = []
        async for ev in run_chat(clean_text, sid, emit_trace=True,
                                 user_id=uid, pre_intent=intent, pre_trace=pre_trace):
            if ev.get("event") == "delta":
                parts.append(ev.get("data", {}).get("text", "") or "")
            yield _sse(ev)
        if parts:
            await store.append(sid, "assistant", "".join(parts), uid=uid)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@router.post("/vision/analyze")
async def vision_analyze(file: UploadFile = File(...), text: str = Form(default=""),
                         user: dict = Depends(current_user)):
    """只识别不定论：给前端做「先看图再决定问什么」的预检。"""
    from ..common.errors import CookRagError

    uid = user["uid"]
    # 与 /vision/search 同口径限流：预检接口同样烧 VLM 配额，不能裸奔
    await rate_limit_check(f"vis:{uid}")
    data = await file.read()
    try:
        saved = storage.save_upload(data)
    except ValueError as exc:
        raise CookRagError(message=str(exc), code="E_BAD_INPUT", http_status=400,
                           user_message=str(exc)) from exc
    set_image_owner(saved["image_id"], uid)
    vr = await understand_image(saved["path"])
    if vr.tier == "off_scope":
        storage.delete(saved["image_id"])
        delete_image_owner(saved["image_id"])
    thumb_url = (f"/v1/vision/image/{saved['image_id']}"
                 f"?token={issue_image_token(saved['image_id'], uid)}")
    return Envelope(ok=True, data={"image_id": saved["image_id"],
                                   "thumb_url": thumb_url,
                                   "vision": vr.to_trace(),
                                   "ingredients": vr.ingredients,
                                   "tier": vr.tier}, trace_id=get_trace_id())


@router.get("/vision/search_text")
async def vision_search_text(q: str = Query(default=""), query: str = Query(default=""),
                             top_k: int = Query(default=5, ge=1, le=20),
                             user: dict = Depends(current_user)):
    """文字找图（ImageVectorStore.search_by_text）：按描述匹配菜谱配图，向量没命中再退 ES 关键词。"""
    text = (query or q or "").strip()
    if not text:
        return Envelope(ok=True, data={"query": "", "items": [], "backend": "none"},
                        trace_id=get_trace_id())
    from ..vision.encoder import get_encoder
    from ..vision.indexer import ImageKeywordStore, get_image_store

    items: list[dict] = []
    backend = "clip"
    enc = get_encoder()
    if getattr(enc, "available", False):
        try:
            items = await asyncio.to_thread(get_image_store().search_by_text, text, top_k)
        except Exception as exc:  # noqa: BLE001
            log.warning("vision_text_search_failed", error=str(exc)[:120])
    if not items:
        backend = "es"
        try:
            items = await asyncio.to_thread(ImageKeywordStore().search, text, top_k)
        except Exception as exc:  # noqa: BLE001
            log.warning("vision_keyword_search_failed", error=str(exc)[:120])
    return Envelope(ok=True, trace_id=get_trace_id(),
                    data={"query": text, "items": items[:top_k], "backend": backend})


@router.get("/vision/image/{image_id}")
async def vision_image(image_id: str, thumb: bool = True,
                       token: str = Query(default=""),
                       user: dict | None = Depends(optional_user)):
    """取图鉴权：带令牌的请求校验归属；<img> 带不了 header，走签名 query token。

    DECISION: 两种方式都必须命中 {image_id}.owner 归属；本改动之前上传的旧图
    没有归属标记，一律按已过期拒绝（不猜归属，避免旧图变成公开资源）。
    """
    from ..common.errors import CookRagError

    owner = get_image_owner(image_id)
    if owner is None:
        raise CookRagError(message=f"image {image_id} not found", code="E_NOT_FOUND",
                           http_status=404, user_message="这张图已经过期清掉了")
    if user is not None:
        if user["uid"] != owner:
            raise CookRagError(message="image forbidden", code="E_FORBIDDEN",
                               http_status=403, user_message="无权访问这张图片")
    else:
        token_uid = _verify_image_token(image_id, token)
        if token_uid is None:
            raise CookRagError(message="image token invalid", code="E_AUTH",
                               http_status=401, user_message="图片链接已过期，请重新上传")
        if token_uid != owner:
            raise CookRagError(message="image token mismatch", code="E_FORBIDDEN",
                               http_status=403, user_message="无权访问这张图片")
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
