"""跨会话沉淀（P2）：把多个会话里说过的话归纳成「猜猜是什么」的候选口味。

设计取舍：
* 只读会话里的用户原话，不读答案，避免把自己的推荐当成用户偏好；
* 输出一律标 origin=inferred / status=pending，等用户在页面上点头（accept）才真正参与过滤；
* LLM 不可用时不做任何推断，返回 skipped 原因——宁可空白，也不要用规则硬凑出假偏好。
"""
from __future__ import annotations

import json
import re

from ..common.logging import get_logger
from ..llm.client import get_llm
from ..security.accounts import get_session_archive
from ..settings import get_settings
from .profile import coerce_kind, get_profile_store, normalize

log = get_logger("memory.consolidate")

_SYSTEM = (
    "你是口味画像分析器。根据用户在多轮做饭对话里说过的话，归纳他稳定的饮食偏好。"
    "只输出 JSON 数组，不要解释。每项格式："
    '{"kind":"dislike|allergy|like|diet|cuisine","value":"不超过8个字的名词",'
    '"confidence":0.0~1.0,"evidence":"支撑它的一句原话，20字以内"}。'
    "规则：1) 只写有原话支撑的，别猜；2) 单次提到的东西置信度不超过 0.6；"
    "3) 最多 8 条；4) 没有可靠结论就输出 []。"
)
_KIND_WORDS = {"dislike": "不吃", "allergy": "过敏", "like": "喜欢", "diet": "饮食约束",
               "cuisine": "偏好菜系"}


async def _recent_user_texts(uid: str, max_sessions: int = 8, max_chars: int = 3000) -> list[str]:
    archive = get_session_archive()
    sessions = await archive.list(uid, limit=max_sessions)
    texts: list[str] = []
    total = 0
    for s in sessions:
        snap = await archive.get(uid, s["id"])
        for m in (snap or {}).get("messages") or []:
            if m.get("role") != "user":
                continue
            t = str(m.get("text") or "").strip()
            if not t or t.startswith("[图片]"):
                continue
            texts.append(t[:160])
            total += len(t)
            if total > max_chars:
                return texts
    return texts


def _parse_json_array(raw: str) -> list[dict]:
    if not raw:
        return []
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        # 容忍尾逗号这类小毛病
        cleaned = re.sub(r",\s*([\]}])", r"\1", raw[start:end + 1])
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
    return [d for d in data if isinstance(d, dict)]


async def consolidate(uid: str) -> dict:
    store = get_profile_store()
    texts = await _recent_user_texts(uid)
    if len(texts) < 3:
        return {"created": 0, "skipped": "对话还不够，攒够 3 句再猜"}

    existing = await store.list_items(uid)
    manual_norms = {i["norm"] for i in existing if (i.get("origin") or "manual") == "manual"}
    known = {i["norm"]: i for i in existing}

    settings = get_settings()
    if settings.offline_mode or not settings.llm_configured:
        return {"created": 0, "skipped": "离线模式：不做 LLM 推断"}

    dialogue = "\n".join(f"- {t}" for t in texts)
    try:
        raw = await get_llm(settings).generate(
            _SYSTEM, f"用户在这些对话里说过：\n{dialogue}", temperature=0.2, fast=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("consolidate_llm_failed", error=str(exc)[:160])
        return {"created": 0, "skipped": "模型暂时不可用，稍后再试"}

    picked: list[dict] = []
    seen: set[str] = set()
    for d in _parse_json_array(raw):
        value = str(d.get("value") or "").strip()
        if not value or len(value) > 12:
            continue
        norm = normalize(value)
        if not norm or norm in seen or norm in manual_norms:
            continue
        seen.add(norm)
        conf = max(0.3, min(0.85, float(d.get("confidence") or 0.5)))
        # 已经确认过的条目不再降级成 pending
        if known.get(norm, {}).get("status") == "active":
            continue
        picked.append({
            "kind": coerce_kind(str(d.get("kind") or "")),
            "value": value,
            "confidence": conf,
            "evidence": str(d.get("evidence") or "")[:40],
        })
        if len(picked) >= 8:
            break

    if not picked:
        return {"created": 0, "skipped": "这次没归纳出新的偏好"}

    written = await store.upsert_items(uid, picked, source="consolidate",
                                       evidence=picked[0].get("evidence", ""),
                                       origin="inferred", status="pending")
    log.info("consolidated", uid=uid, created=len(written))
    return {"created": len(written), "items": written}
