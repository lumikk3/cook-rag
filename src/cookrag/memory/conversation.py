"""短期记忆（P2）：会话历史读取、滚动摘要、代词补全。

编排器以前从没读过历史，多轮对话必然失忆。这里把「读历史 + 压摘要 + 补指代」
做成一个薄层，答案生成拿到的是可直接拼进 prompt 的文本。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from ..common.logging import get_logger
from ..settings import get_settings
from .store import get_session_store

log = get_logger("memory.conversation")

_PRONOUN = re.compile(r"(它|这道|那道|这个菜|那个菜|这菜|那菜|换成|改成|再来一份|再来一个|还要)")
_MAX_SUMMARY_CHARS = 400


@lru_cache(maxsize=1)
def _dish_names() -> set[str]:
    from ..intent.classifier import _load_dish_names
    return _load_dish_names()


async def session_history(session_id: str | None, query: str | None = None) -> list[dict]:
    """取历史消息，剔除「本轮刚写入的用户问题」，避免自己重复自己。"""
    if not session_id:
        return []
    limit = max(4, get_settings().history_max_turns)
    try:
        msgs = await get_session_store().get(session_id, limit=limit + 2)
    except Exception as exc:  # noqa: BLE001
        log.warning("history_load_failed_degraded", error=str(exc))
        return []
    if query and msgs:
        last = msgs[-1]
        if last.get("role") == "user" and (last.get("content") or "").strip() == query.strip():
            msgs = msgs[:-1]
    return msgs[-limit:]


def _format_turns(msgs: list[dict], *, max_chars: int = 700) -> str:
    out: list[str] = []
    total = 0
    for m in reversed(msgs):
        role = "用户" if m.get("role") == "user" else "助手"
        text = re.sub(r"\s+", " ", m.get("content") or "").strip()
        if not text:
            continue
        text = text[:160]
        line = f"{role}：{text}"
        if total + len(line) > max_chars:
            break
        out.append(line)
        total += len(line)
    out.reverse()
    return "\n".join(out)


async def rolling_summary(session_id: str | None, history: list[dict]) -> str:
    """历史过长时把早期对话压成一段摘要，缓存在 Redis，条数不回退就复用。"""
    trigger = get_settings().history_summary_trigger
    if not session_id or len(history) <= trigger:
        return ""
    keep_tail = 4
    early = history[:-keep_tail]
    if not early:
        return ""

    cache = await _cache_get(session_id)
    if cache and cache.get("mark", 0) >= len(early):
        return cache.get("text", "")

    text = _format_turns(early, max_chars=_MAX_SUMMARY_CHARS * 2)
    summary = ""
    try:
        from ..llm.client import get_llm
        prompt = (
            "把下面这段做菜对话压缩成不超过 120 字的中文摘要，只保留：用户在做什么菜、"
            "提过的口味/忌口/人数/时间限制、已经给出的结论。不要编号，不要复述原句。\n\n" + text
        )
        summary = (await get_llm().generate("你是对话摘要器。", prompt, fast=True)).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("summary_llm_failed_degraded", error=str(exc))
    if not summary:
        summary = _format_turns(early, max_chars=_MAX_SUMMARY_CHARS)
    summary = summary[: _MAX_SUMMARY_CHARS * 2]
    await _cache_set(session_id, {"mark": len(early), "text": summary})
    return summary


async def _cache_get(session_id: str) -> dict | None:
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(get_settings().redis_url)
        try:
            raw = await r.get(f"summary:{session_id}")
        finally:
            await r.aclose()
        return json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001
        return None


async def _cache_set(session_id: str, payload: dict) -> None:
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(get_settings().redis_url)
        try:
            await r.set(f"summary:{session_id}", json.dumps(payload, ensure_ascii=False), ex=86400)
        finally:
            await r.aclose()
    except Exception:  # noqa: BLE001
        return


def last_dish(history: list[dict]) -> str | None:
    """从历史里找最近提到的菜名（用户先说、助手后答都算）。"""
    names = _dish_names()
    for m in reversed(history):
        text = (m.get("content") or "")
        hit = next((n for n in sorted(names, key=len, reverse=True) if n and n in text), None)
        if hit:
            return hit
    return None


def resolve_anaphora(query: str, history: list[dict]) -> tuple[str, bool]:
    """「那它要多少盐」→「红烧肉 要多少盐」；不做改写就原样返回。"""
    if not history:
        return query, False
    q = query.strip()
    short = len(q) <= 10
    if not (_PRONOUN.search(q) or (short and q.endswith("呢"))):
        return query, False
    dish = last_dish(history)
    if not dish:
        return query, False
    core = _PRONOUN.sub("", q)
    core = re.sub(r"^[，,、。\s]+", "", core).strip()
    core = re.sub(r"^(那|这|它|它们|那个|这个|道)+", "", core).strip()
    if not core or core == q:
        core = q
    resolved = f"{dish} {core}".strip()
    return resolved, resolved != query
