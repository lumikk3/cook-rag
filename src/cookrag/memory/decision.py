"""决策快照（自解释 P0）：把每轮「为什么这么排」留下来，供下一轮追问时回答。

为什么单独存：解释请求不该重新检索。用户问「为什么先推荐它」，如果又跑一遍检索，
拿到的是一份新的候选，跟上一轮说的可能不是同一道菜，等于换个答案糊弄人。
所以每轮把「候选 / 位次 / 重排分 / 通道 / judge 结论 / 当时的约束」落一份快照，
解释时只读快照、不检索、不调大模型（避免模型自己编理由）。

存储：Redis list（每个会话保留最近 3 份），不可用时退化为进程内字典。
"""
from __future__ import annotations

import json
import time

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("memory.decision")

KEEP = 3
_LOCAL: dict[str, list[dict]] = {}
_CLIENT = None
_DEGRADED = False


async def _redis():
    global _CLIENT, _DEGRADED
    if _DEGRADED:
        return None
    if _CLIENT is not None:
        return _CLIENT
    try:
        from redis.asyncio import Redis
        _CLIENT = Redis.from_url(get_settings().redis_url)
        await _CLIENT.ping()
        return _CLIENT
    except Exception as exc:  # noqa: BLE001
        log.warning("decision_store_degraded", error=str(exc)[:120])
        _DEGRADED = True
        _CLIENT = None
        return None


async def save_snapshot(session_id: str | None, snapshot: dict) -> None:
    if not session_id:
        return
    snap = {**snapshot, "ts": time.time()}
    r = await _redis()
    if r is None:
        buf = _LOCAL.setdefault(session_id, [])
        buf.append(snap)
        del buf[:-KEEP]
        return
    try:
        await r.rpush(f"decision:{session_id}", json.dumps(snap, ensure_ascii=False))
        await r.ltrim(f"decision:{session_id}", -KEEP, -1)
    except Exception as exc:  # noqa: BLE001
        log.warning("decision_save_failed", error=str(exc)[:120])


async def last_snapshot(session_id: str | None, back: int = 0) -> dict | None:
    """back=0 取最近一轮，1 取上一轮，以此类推。"""
    if not session_id:
        return None
    r = await _redis()
    if r is None:
        buf = _LOCAL.get(session_id) or []
        return buf[-1 - back] if len(buf) > back else None
    try:
        items = await r.lrange(f"decision:{session_id}", -KEEP, -1)
    except Exception as exc:  # noqa: BLE001
        log.warning("decision_load_failed", error=str(exc)[:120])
        return None
    rows = []
    for raw in items:
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return rows[-1 - back] if len(rows) > back else None
