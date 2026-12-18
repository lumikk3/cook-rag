"""会话记忆存储（规格书 T9）：Redis 优先，不可用时降级为进程内字典并记录 degraded。"""
from __future__ import annotations

import json
import time
from collections import defaultdict, deque

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("memory")

# DECISION: 键按 uid 分桶 session:{uid}:{sid}——只按 sid 存的话，知道别人的 sid
# 就能读写其多轮上下文（水平越权）。匿名/未传 uid 统一落 "anon" 桶；
# 登录用户的 uid 由 api 层从令牌解析后经 uid= 传入，绝不可信 body 里的 user_id。
_ANON_BUCKET = "anon"


def session_key(uid: str | None, session_id: str) -> str:
    bucket = (uid or "").strip() or _ANON_BUCKET
    return f"session:{bucket}:{session_id}"


def state_key(uid: str | None, session_id: str) -> str:
    bucket = (uid or "").strip() or _ANON_BUCKET
    return f"state:{bucket}:{session_id}"


class SessionStore:
    def __init__(self, redis_url: str | None = None) -> None:
        self._url = redis_url or get_settings().redis_url
        self._local: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))
        self._state: dict[str, dict] = defaultdict(dict)
        self._degraded = False
        self._redis = None

    async def _client(self):
        if self._degraded:
            return None
        if self._redis is not None:
            return self._redis
        try:
            from redis.asyncio import Redis
            self._redis = Redis.from_url(self._url)
            await self._redis.ping()
            return self._redis
        except Exception as exc:  # noqa: BLE001
            log.warning("session_store_redis_unavailable_degraded", error=str(exc))
            self._degraded = True
            self._redis = None
            return None

    async def append(self, session_id: str, role: str, content: str,
                     meta: dict | None = None, *, uid: str | None = None) -> None:
        msg = {"role": role, "content": content, "ts": time.time(), "meta": meta or {}}
        key = session_key(uid, session_id)
        r = await self._client()
        if r is None:
            self._local[key].append(msg)
            return
        await r.rpush(key, json.dumps(msg, ensure_ascii=False))
        await r.ltrim(key, -50, -1)

    async def get(self, session_id: str, limit: int = 20, *,
                  uid: str | None = None) -> list[dict]:
        key = session_key(uid, session_id)
        r = await self._client()
        if r is None:
            return list(self._local[key])[-limit:]
        raw = await r.lrange(key, -limit, -1)
        out = []
        for b in raw:
            try:
                out.append(json.loads(b))
            except json.JSONDecodeError:
                continue
        return out

    async def clear(self, session_id: str, *, uid: str | None = None) -> None:
        key = session_key(uid, session_id)
        self._state.pop(key, None)
        r = await self._client()
        if r is None:
            self._local[key].clear()
            return
        await r.delete(key, state_key(uid, session_id))

    async def set_state(self, session_id: str, name: str, value,
                        *, uid: str | None = None) -> None:
        """会话级结构化状态（当前在聊的菜等）。存哈希而不是消息文本：
        助手回答里常常只写「这菜」，靠扫字符串猜不出上下文。"""
        key = state_key(uid, session_id)
        payload = json.dumps(value, ensure_ascii=False)
        r = await self._client()
        if r is None:
            self._state[key][name] = payload
            return
        await r.hset(key, name, payload)
        await r.expire(key, 86400)

    async def get_state(self, session_id: str, name: str, default=None,
                        *, uid: str | None = None):
        key = state_key(uid, session_id)
        r = await self._client()
        raw = None
        if r is None:
            raw = self._state.get(key, {}).get(name)
        else:
            raw = await r.hget(key, name)
            raw = raw.decode() if isinstance(raw, bytes) else raw
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default


_STORE: SessionStore | None = None


def get_session_store() -> SessionStore:
    global _STORE
    if _STORE is None:
        _STORE = SessionStore()
    return _STORE
