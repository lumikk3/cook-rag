"""跨会话沉淀（P2）：把多个会话里说过的话归纳成「猜猜是什么」的候选口味。

设计取舍：
* 只读会话里的用户原话，不读答案，避免把自己的推荐当成用户偏好；
* 输出一律标 origin=inferred，等用户在页面上点头（accept）才真正参与过滤；
* 每条候选带自己的 evidence（原话）。DECISION: 原先整批共用第一条的 evidence，
  用户看到 8 张卡片的依据都是同一句「我今天想吃牛肉」；
* 写库前过 candidate 模块的确定性校验：口径不对、证据对不上原话的一律丢；
* 同一条被反复重猜不会再加 hits/置信度（profile._next_counters），
  所以「出现 N 次」回到「用户真的说过 N 句不同的话」；
* LLM 不可用 / Redis 锁被占用 / 已表态过的条目不重复猜，返回 skipped 原因。
"""
from __future__ import annotations

import json
import re

from ..common.logging import get_logger
from ..llm.client import get_llm
from ..security.accounts import get_session_archive
from ..settings import get_settings
from .candidate import blocked_by_mute, clean_evidence, evidence_supported, valid_candidate
from .profile import coerce_kind, get_profile_store, normalize

log = get_logger("memory.consolidate")

_SYSTEM = (
    "你是口味画像分析器。根据用户在多轮做饭对话里说过的话，归纳他稳定的饮食偏好。"
    "只输出 JSON 数组，不要解释。每项格式："
    '{"kind":"dislike|allergy|like|diet|cuisine","value":"不超过8个字的名词",'
    '"confidence":0.0~1.0,"evidence":"支撑这一条的原话，20字以内"}。'
    "规则：1) evidence 必须是用户原话里真能支撑这一条的一句，不能把别条的依据安到这条上；"
    "2) value 只能是食材、口味、菜系，或明确的长期饮食约束（减脂、低盐、素食这类）；"
    "3) 不要写做法、厨具、菜名、餐制（几菜一汤、简餐、快手）；"
    "4) 「今天/今晚想吃什么」这类当下诉求不算长期偏好，除非用户明说这是他的习惯；"
    "5) 单次提到置信度不超过 0.6；6) 最多 8 条，没有可靠结论就输出 []。"
)
_KIND_WORDS = {"dislike": "不吃", "allergy": "过敏", "like": "喜欢", "diet": "饮食约束",
               "cuisine": "偏好菜系"}
_LOCK_TTL_S = 60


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


def _pick_candidates(data: list[dict], known: dict[str, dict], manual_norms: set[str],
                     dialogue: str, muted: list[str] | None = None) -> list[dict]:
    """LLM 原始 JSON → 可写库候选：口径不对、证据对不上原话、已表态过的一律丢。"""
    picked: list[dict] = []
    seen: set[str] = set()
    for d in data:
        value = str(d.get("value") or "").strip()
        if not value or len(value) > 12:
            continue
        kind = coerce_kind(str(d.get("kind") or ""))
        if not valid_candidate(kind, value):
            continue
        if blocked_by_mute(value, muted):
            continue
        norm = normalize(value)
        if not norm or norm in seen or norm in manual_norms:
            continue
        prev = known.get(norm)
        if prev:
            # 已采信的不用再猜；用户否掉/叫停过的也不许原地复活
            if (prev.get("status") or "active") in ("active", "rejected", "muted"):
                continue
        evidence = clean_evidence(str(d.get("evidence") or ""))
        if not evidence_supported(evidence, dialogue):
            continue
        # 只有过敏越级生效（安全优先），其余一律等用户点头
        picked.append({
            "kind": kind,
            "value": value,
            "confidence": max(0.3, min(0.85, float(d.get("confidence") or 0.5))),
            "evidence": evidence,
            "status": "active" if kind == "allergy" else "pending",
        })
        seen.add(norm)
        if len(picked) >= 8:
            break
    return picked


async def _try_lock(uid: str) -> bool:
    """同一个人同时只允许跑一次归纳，防双击并发写两轮。Redis 不可用时不阻断。"""
    try:
        from redis.asyncio import Redis
        client = Redis.from_url(get_settings().redis_url)
        try:
            return bool(await client.set(f"profile:consolidate:{uid}", "1", nx=True, ex=_LOCK_TTL_S))
        finally:
            await client.aclose()
    except Exception:  # noqa: BLE001
        return True


async def _release_lock(uid: str) -> None:
    try:
        from redis.asyncio import Redis
        client = Redis.from_url(get_settings().redis_url)
        try:
            await client.delete(f"profile:consolidate:{uid}")
        finally:
            await client.aclose()
    except Exception:  # noqa: BLE001
        return


async def _run(uid: str, texts: list[str], store, settings) -> dict:
    existing = await store.list_items(uid)
    manual_norms = {i["norm"] for i in existing if (i.get("origin") or "manual") == "manual"}
    known = {i["norm"]: i for i in existing}
    muted = [i["norm"] for i in existing
             if i.get("status") == "muted" and i.get("norm")]
    dialogue = "\n".join(f"- {t}" for t in texts)

    try:
        raw = await get_llm(settings).generate(
            _SYSTEM, f"用户在这些对话里说过：\n{dialogue}", temperature=0.2, fast=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("consolidate_llm_failed", error=str(exc)[:160])
        return {"created": 0, "skipped": "模型暂时不可用，稍后再试"}

    picked = _pick_candidates(_parse_json_array(raw), known, manual_norms, dialogue, muted)
    if not picked:
        return {"created": 0, "skipped": "这次没归纳出新的偏好"}

    written = await store.upsert_items(uid, picked, source="consolidate", origin="inferred")
    log.info("consolidated", uid=uid, created=len(written))
    return {"created": len(written), "items": written}


async def consolidate(uid: str) -> dict:
    store = get_profile_store()
    texts = await _recent_user_texts(uid)
    if len(texts) < 3:
        return {"created": 0, "skipped": "对话还不够，攒够 3 句再猜"}

    settings = get_settings()
    if settings.offline_mode or not settings.llm_configured:
        return {"created": 0, "skipped": "离线模式：不做 LLM 推断"}

    if not await _try_lock(uid):
        return {"created": 0, "skipped": "正在归纳上一轮，稍等几秒再来"}
    try:
        return await _run(uid, texts, store, settings)
    finally:
        await _release_lock(uid)
