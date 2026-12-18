"""短期记忆（P2）：会话历史读取、滚动摘要、代词补全。

编排器以前从没读过历史，多轮对话必然失忆。这里把「读历史 + 压摘要 + 补指代」
做成一个薄层，答案生成拿到的是可直接拼进 prompt 的文本。
"""
from __future__ import annotations

import hashlib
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


async def session_messages(session_id: str | None, *, limit: int = 60,
                           user_id: str | None = None) -> list[dict]:
    """读会话消息：Redis 短期记忆优先；Redis 为空/不可用时回灌 PG 会话存档。

    服务重启、Redis 驱逐或换设备后，`session:{uid}:{sid}` 会丢，但用户在会话列表里点开
    旧会话继续聊时，`chat_session` 里其实还存着完整消息。这里把存档回灌进来，
    避免多轮上下文说断就断。
    """
    if not session_id:
        return []
    msgs: list[dict] = []
    try:
        # uid 分桶（session:{uid}:{sid}），与 api 层写入用同一把 key
        msgs = await get_session_store().get(session_id, limit=limit, uid=user_id)
    except Exception as exc:  # noqa: BLE001
        log.warning("history_load_failed_degraded", error=str(exc))
    if not msgs and user_id:
        try:
            from ..security.accounts import get_session_archive
            snap = await get_session_archive().get(user_id, session_id)
            raw = (snap or {}).get("messages") or []
            msgs = [m for m in raw if isinstance(m, dict) and m.get("content") is not None]
            # 回灌缓存，后续同一会话不必再查 PG
            for m in msgs[-20:]:
                try:
                    await get_session_store().append(
                        session_id, str(m.get("role") or "user"),
                        str(m.get("content") or ""), meta={"restored": True},
                        uid=user_id)
                except Exception:  # noqa: BLE001
                    break
        except Exception as exc:  # noqa: BLE001
            log.warning("history_archive_fallback_failed", error=str(exc)[:120])
    return msgs[-limit:]


async def session_history(session_id: str | None, query: str | None = None,
                          user_id: str | None = None) -> list[dict]:
    """取历史消息，剔除「本轮刚写入的用户问题」，避免自己重复自己。"""
    if not session_id:
        return []
    limit = max(4, get_settings().history_max_turns)
    msgs = await session_messages(session_id, limit=limit + 2, user_id=user_id)
    if not msgs:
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


async def rolling_summary(session_id: str | None, history: list[dict],
                          query: str | None = None,
                          user_id: str | None = None) -> str:
    """历史过长时把早期对话压成一段摘要，缓存在 Redis，早期内容变了才重算。

    DECISION: 缓存不能只比「early 的条数」——原先是 `mark >= len(early)`，而
    history 被 limit=12 截断后 early 最多 8 条，第一次写进去就永久命中，摘要
    再也不滚动。改成比对「被摘要的早期消息内容指纹」，新消息滚进来指纹就变。
    """
    trigger = get_settings().history_summary_trigger
    if not session_id or len(history) <= trigger:
        return ""
    keep_tail = 4
    # 摘要应覆盖比「送进 prompt 的最近 12 条」更长的窗口，否则一触发就封顶
    full = await session_messages(session_id, limit=50, user_id=user_id)
    if query and full:
        last = full[-1]
        if last.get("role") == "user" and (last.get("content") or "").strip() == query.strip():
            full = full[:-1]
    msgs = full if len(full) > len(history) else history
    if len(msgs) <= trigger:
        return ""
    early = msgs[:-keep_tail]
    if not early:
        return ""

    text = _format_turns(early, max_chars=_MAX_SUMMARY_CHARS * 4)
    fp = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    cache = await _cache_get(session_id, user_id)
    if cache and cache.get("fp") == fp and cache.get("text"):
        return cache.get("text", "")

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
    await _cache_set(session_id, {"fp": fp, "mark": len(early), "text": summary},
                     user_id=user_id)
    return summary


def _summary_key(session_id: str, user_id: str | None) -> str:
    # DECISION: 摘要缓存与会话消息同口径按 uid 分桶，防跨用户读到别人会话的摘要
    bucket = (user_id or "").strip() or "anon"
    return f"summary:{bucket}:{session_id}"


async def _cache_get(session_id: str, user_id: str | None = None) -> dict | None:
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(get_settings().redis_url)
        try:
            raw = await r.get(_summary_key(session_id, user_id))
        finally:
            await r.aclose()
        return json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001
        return None


async def _cache_set(session_id: str, payload: dict,
                     user_id: str | None = None) -> None:
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(get_settings().redis_url)
        try:
            await r.set(_summary_key(session_id, user_id),
                        json.dumps(payload, ensure_ascii=False), ex=86400)
        finally:
            await r.aclose()
    except Exception:  # noqa: BLE001
        return


def _name_in(text: str, names: set[str]) -> str | None:
    """取文本里「最先出现」的菜名（同位置取最长），符合人读答案时的关注顺序。"""
    best: str | None = None
    best_pos = len(text) + 1
    for n in names:
        if not n:
            continue
        pos = text.find(n)
        if pos < 0:
            continue
        if pos < best_pos or (pos == best_pos and len(n) > len(best or "")):
            best, best_pos = n, pos
    return best


def last_dish(history: list[dict]) -> str | None:
    """从历史上找「最近一轮」提到的菜名（上一轮答案优先，其次上一句用户问话）。

    DECISION: 原实现从末尾一路往回扫到任意一条提过菜的消息，于是
    「怎么用微波炉」之后问「这道菜怎么做」会被更早几轮的柱候牛腩劫持，答非所问。
    代词只指代上一轮刚刚出现的菜：上一轮没提菜，就没有可指代的对象。
    """
    names = _dish_names()
    for m in reversed(history[-2:]):
        hit = _name_in(m.get("content") or "", names)
        if hit:
            return hit
    return None


async def get_active_dish(session_id: str | None, uid: str | None) -> str | None:
    """读会话级「当前在聊的菜」。比扫历史文本可靠：答案里常常只写「这菜」。"""
    if not session_id:
        return None
    from .store import get_session_store
    try:
        value = await get_session_store().get_state(session_id, "active_dish", uid=uid)
    except Exception:  # noqa: BLE001
        return None
    return str(value) if value else None


async def set_active_dish(session_id: str | None, uid: str | None,
                          dish: str | None) -> None:
    if not session_id or not dish:
        return
    from .store import get_session_store
    try:
        await get_session_store().set_state(session_id, "active_dish", dish, uid=uid)
    except Exception:  # noqa: BLE001
        return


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
