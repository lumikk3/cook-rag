"""长期画像存储（P3/P4）：Postgres 为主，不可用时降级进程内字典。

一条偏好 = (user_id, kind, norm) 唯一。重复提到只提升 confidence / hits / last_seen，
保证「说过三次的口味」比「只提过一次的」更可信，也避免同义重复（西红柿 vs 番茄）。
"""
from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("memory.profile")

KINDS = ("dislike", "allergy", "like", "diet", "cuisine")
KIND_LABEL = {
    "dislike": "不吃",
    "allergy": "过敏",
    "like": "喜欢",
    "diet": "饮食约束",
    "cuisine": "偏好菜系",
}

# 常见食材/口味别名归一，避免「番茄/西红柿」这类重复条目
_ALIAS: dict[str, str] = {
    "西红柿": "番茄", "圣女果": "番茄", "小番茄": "番茄",
    "马铃薯": "土豆", "洋芋": "土豆", "土豆片": "土豆",
    "鸡子": "鸡蛋", "蛋": "鸡蛋", "鸡蛋液": "鸡蛋",
    "五花": "五花肉", "猪五花": "五花肉",
    "香菜": "香菜", "芫荽": "香菜",
    "生抽": "酱油", "老抽": "酱油",
    "花甲": "蛤蜊", "蛤蜊": "蛤蜊",
    "虾仁": "虾", "大虾": "虾", "基围虾": "虾",
    "青椒": "辣椒", "小米辣": "辣椒", "辣椒": "辣椒",
    "少油": "少油", "不油": "少油", "清淡": "清淡",
}

_PREFIX = re.compile(r"^(不要|不吃|不喜欢|不能吃|忌|忌口|别放|少放|多放|爱吃|喜欢吃|喜欢|偏好)")


def normalize(value: str) -> str:
    """去掉口语前缀、标点，做别名归一，得到稳定的去重键。"""
    v = (value or "").strip()
    v = _PREFIX.sub("", v)
    v = re.sub(r"[，。、；！？,.;!?\"'“”‘’（）()【】\[\] ]", "", v)
    if len(v) > 12:
        v = v[:12]
    return _ALIAS.get(v, v)


def coerce_kind(raw: str) -> str:
    r = (raw or "").strip().lower()
    if r in KINDS:
        return r
    if re.search(r"(过敏|过敏源|不能吃)", r):
        return "allergy"
    if re.search(r"(不吃|不要|忌|讨厌|反感|不喜欢)", r):
        return "dislike"
    if re.search(r"(喜欢|爱吃|偏爱|偏好)", r):
        return "like"
    if re.search(r"(减脂|低盐|低糖|少油|清淡|控糖|素食|健身)", r):
        return "diet"
    return "dislike"


_DDL = """
CREATE TABLE IF NOT EXISTS profile_item (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    value       TEXT NOT NULL,
    norm        TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 0.8,
    source      TEXT NOT NULL DEFAULT '',
    evidence    TEXT NOT NULL DEFAULT '',
    hits        INTEGER NOT NULL DEFAULT 1,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, kind, norm)
)
"""

# 双区改造（2026-12）：手填的「我说了才算」与系统推测的「猜猜是什么」共用一张表，
# 用 origin 区分来源、status 区分推测条目是否已被用户确认。
_MIGRATE = (
    "ALTER TABLE profile_item ADD COLUMN IF NOT EXISTS origin TEXT NOT NULL DEFAULT 'manual'",
    "ALTER TABLE profile_item ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'",
    "ALTER TABLE profile_item ADD COLUMN IF NOT EXISTS decided_at TIMESTAMPTZ",
)


class ProfileStore:
    def __init__(self) -> None:
        self._pool: Any = None
        self._pg_degraded = False
        self._mem: dict[str, list[dict]] = {}
        self._mem_seq = 0
        self._ddl_ready = False
        self._lock = asyncio.Lock()

    # ---------- 连接 ----------
    async def _get_pool(self):
        if self._pg_degraded:
            return None
        if self._pool is not None and self._ddl_ready:
            return self._pool
        async with self._lock:
            if self._pool is None:
                try:
                    import asyncpg
                    dsn = get_settings().pg_dsn.replace("+asyncpg", "")
                    self._pool = await asyncio.wait_for(asyncpg.create_pool(dsn, min_size=1, max_size=4), 5)
                except Exception as exc:  # noqa: BLE001
                    log.warning("profile_pg_unavailable_degraded", error=str(exc))
                    self._pg_degraded = True
                    return None
            if not self._ddl_ready:
                try:
                    await self._pool.execute(_DDL)
                    for stmt in _MIGRATE:
                        await self._pool.execute(stmt)
                    self._ddl_ready = True
                except Exception as exc:  # noqa: BLE001
                    log.warning("profile_ddl_failed_degraded", error=str(exc))
                    self._pg_degraded = True
                    return None
        return self._pool

    # ---------- 读 ----------
    async def list_items(self, user_id: str, kinds: tuple[str, ...] | None = None,
                         view: str | None = None) -> list[dict]:
        """view: manual=用户自己定的，inferred=系统猜的，None=全部。"""
        pool = await self._get_pool()
        if pool is None:
            rows = self._mem.get(user_id, [])
            out = [r for r in rows if not kinds or r["kind"] in kinds]
            return [r for r in out if not view or r.get("origin", "manual") == view]
        try:
            sql = ("SELECT id, user_id, kind, value, norm, confidence, source, evidence, hits,"
                   "       origin, status, decided_at, created_at, last_seen_at"
                   "       FROM profile_item WHERE user_id=$1"
                   " ORDER BY kind, confidence DESC, last_seen_at DESC")
            async with pool.acquire() as conn:
                recs = await conn.fetch(sql, user_id)
            out = []
            for r in recs:
                d = dict(r)
                if kinds and d["kind"] not in kinds:
                    continue
                if view and d.get("origin", "manual") != view:
                    continue
                for key in ("created_at", "last_seen_at", "decided_at"):
                    if d.get(key) is not None and hasattr(d[key], "isoformat"):
                        d[key] = d[key].isoformat()
                d["kind_label"] = KIND_LABEL.get(d["kind"], d["kind"])
                d.setdefault("origin", "manual")
                d.setdefault("status", "active")
                out.append(d)
            return out
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_list_failed_degraded", error=str(exc))
            self._pg_degraded = True
            return self._mem.get(user_id, [])

    # ---------- 写 ----------
    async def upsert_items(self, user_id: str, items: list[dict],
                           source: str = "", evidence: str = "",
                           origin: str = "manual", status: str = "active") -> list[dict]:
        """items: [{kind, value, confidence?}]，按 (kind, norm) 去重并提权。

        origin=manual 表示用户自己定的（会覆盖同名的推测条目），
        origin=inferred 表示系统从对话里猜的（默认 status=pending，等用户点头）。
        """
        clean: list[dict] = []
        for it in items:
            value = str(it.get("value", "")).strip()
            if not value or len(value) > 20:
                continue
            norm = normalize(value)
            if not norm:
                continue
            clean.append({
                "kind": coerce_kind(it.get("kind", "")),
                "value": value,
                "norm": norm,
                "confidence": float(it.get("confidence", 0.8) or 0.8),
            })
        if not clean:
            return []

        pool = await self._get_pool()
        if pool is None:
            return self._upsert_mem(user_id, clean, source, evidence, origin, status)

        sql = """
        INSERT INTO profile_item (user_id, kind, value, norm, confidence, source, evidence,
                                  origin, status)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
        ON CONFLICT (user_id, kind, norm) DO UPDATE SET
            value        = EXCLUDED.value,
            confidence   = LEAST(1.0, GREATEST(profile_item.confidence, EXCLUDED.confidence) + 0.05),
            hits         = profile_item.hits + 1,
            last_seen_at = now(),
            source       = CASE WHEN EXCLUDED.source <> '' THEN EXCLUDED.source ELSE profile_item.source END,
            evidence     = CASE WHEN EXCLUDED.evidence <> '' THEN EXCLUDED.evidence ELSE profile_item.evidence END,
            origin       = CASE WHEN EXCLUDED.origin = 'manual' THEN 'manual' ELSE profile_item.origin END,
            status       = CASE WHEN EXCLUDED.origin = 'manual' THEN 'active' ELSE profile_item.status END
        RETURNING id, kind, value, norm, confidence, hits, origin, status
        """
        out = []
        try:
            async with pool.acquire() as conn:
                for c in clean:
                    rec = await conn.fetchrow(sql, user_id, c["kind"], c["value"], c["norm"],
                                              c["confidence"], source, evidence, origin, status)
                    if rec:
                        d = dict(rec)
                        d["kind_label"] = KIND_LABEL.get(d["kind"], d["kind"])
                        out.append(d)
            return out
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_upsert_failed_degraded", error=str(exc))
            self._pg_degraded = True
            return self._upsert_mem(user_id, clean, source, evidence, origin, status)

    def _upsert_mem(self, user_id: str, items: list[dict], source: str, evidence: str,
                    origin: str = "manual", status: str = "active") -> list[dict]:
        rows = self._mem.setdefault(user_id, [])
        out = []
        for c in items:
            hit = next((r for r in rows if r["kind"] == c["kind"] and r["norm"] == c["norm"]), None)
            if hit:
                hit["confidence"] = min(1.0, max(hit["confidence"], c["confidence"]) + 0.05)
                hit["hits"] += 1
                hit["last_seen_at"] = time.time()
                if source:
                    hit["source"] = source
                if evidence:
                    hit["evidence"] = evidence
                if origin == "manual":
                    hit["origin"] = "manual"
                    hit["status"] = "active"
            else:
                self._mem_seq += 1
                hit = {"id": self._mem_seq, "user_id": user_id, "kind": c["kind"], "value": c["value"],
                       "norm": c["norm"], "confidence": c["confidence"], "source": source,
                       "evidence": evidence, "hits": 1, "origin": origin, "status": status,
                       "decided_at": None,
                       "created_at": time.time(),
                       "last_seen_at": time.time(), "kind_label": KIND_LABEL.get(c["kind"], c["kind"])}
                rows.append(hit)
            out.append(dict(hit))
        return out

    async def delete_item(self, user_id: str, item_id: int) -> bool:
        pool = await self._get_pool()
        if pool is None:
            rows = self._mem.get(user_id, [])
            before = len(rows)
            self._mem[user_id] = [r for r in rows if r["id"] != item_id]
            return len(self._mem[user_id]) < before
        try:
            async with pool.acquire() as conn:
                res = await conn.execute("DELETE FROM profile_item WHERE user_id=$1 AND id=$2",
                                         user_id, item_id)
            return str(res).endswith("1")
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_delete_failed", error=str(exc))
            return False

    async def forget(self, user_id: str, value: str | None = None,
                     view: str = "all") -> int:
        """遗忘：给值则按归一化键删（可删一类），不给则清空该区域。"""
        pool = await self._get_pool()
        if pool is None:
            rows = self._mem.get(user_id, [])
            norm = normalize(value) if value else None

            def _keep(r: dict) -> bool:
                if view != "all" and r.get("origin", "manual") != view:
                    return True
                if norm is not None:
                    return r["norm"] != norm
                return False

            before = len(rows)
            self._mem[user_id] = [r for r in rows if _keep(r)]
            return before - len(self._mem[user_id])
        where = "user_id=$1"
        args: list[Any] = [user_id]
        if view != "all":
            args.append(view)
            where += f" AND origin=${len(args)}"
        if value is not None:
            args.append(normalize(value))
            where += f" AND norm=${len(args)}"
        try:
            async with pool.acquire() as conn:
                res = await conn.execute(f"DELETE FROM profile_item WHERE {where}", *args)
            return int(str(res).split()[-1]) if str(res).split()[-1].isdigit() else 0
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_forget_failed", error=str(exc))
            return 0

    async def decide(self, user_id: str, item_id: int, action: str) -> dict | None:
        """对一条「系统猜的」口味表态：accept=确实这样，reject=猜错了，mute=别再提这条。"""
        status = {"accept": "active", "reject": "rejected", "mute": "muted"}.get(action)
        if status is None:
            return None
        pool = await self._get_pool()
        if pool is None:
            for r in self._mem.get(user_id, []):
                if r["id"] == item_id:
                    r["status"] = status
                    r["decided_at"] = time.time()
                    return dict(r)
            return None
        try:
            async with pool.acquire() as conn:
                rec = await conn.fetchrow(
                    "UPDATE profile_item SET status=$3, decided_at=now()"
                    " WHERE id=$1 AND user_id=$2"
                    " RETURNING id, kind, value, norm, confidence, hits, origin, status, decided_at",
                    item_id, user_id, status)
            return dict(rec) if rec else None
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_decide_failed", error=str(exc))
            return None

    async def merge_user(self, old_uid: str, new_uid: str) -> int:
        """匿名认领：把 old_uid 的画像并到 new_uid（同名条目取置信度更高的、提及次数相加）。"""
        if not old_uid or old_uid == new_uid:
            return 0
        pool = await self._get_pool()
        if pool is None:
            rows = self._mem.get(old_uid, [])
            moved = self._upsert_mem(new_uid, [{"kind": r["kind"], "value": r["value"],
                                                "norm": r["norm"], "confidence": r["confidence"]}
                                               for r in rows], "", "", "manual", "active") if rows else []
            self._mem[old_uid] = []
            return len(moved)
        try:
            async with pool.acquire() as conn:
                recs = await conn.fetch(
                    "SELECT kind, value, norm, confidence, source, evidence, hits, origin, status"
                    " FROM profile_item WHERE user_id=$1", old_uid)
                for r in recs:
                    await conn.execute(
                        "INSERT INTO profile_item (user_id, kind, value, norm, confidence, source,"
                        "   evidence, hits, origin, status)"
                        " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)"
                        " ON CONFLICT (user_id, kind, norm) DO UPDATE SET"
                        "   confidence=GREATEST(profile_item.confidence, EXCLUDED.confidence),"
                        "   hits=profile_item.hits + EXCLUDED.hits,"
                        "   origin=CASE WHEN EXCLUDED.origin='manual' THEN 'manual'"
                        "               ELSE profile_item.origin END",
                        new_uid, r["kind"], r["value"], r["norm"], r["confidence"],
                        r["source"], r["evidence"], r["hits"], r["origin"], r["status"])
                await conn.execute("DELETE FROM profile_item WHERE user_id=$1", old_uid)
            return len(recs)
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_merge_failed", error=str(exc))
            return 0

    async def decay(self, user_id: str, ttl_days: int | None = None) -> int:
        """TTL：低置信度且长期未再提及的偏好自动过期，避免画像越攒越脏。"""
        days = ttl_days if ttl_days is not None else get_settings().profile_ttl_days
        pool = await self._get_pool()
        if pool is None:
            cutoff = time.time() - days * 86400
            rows = self._mem.get(user_id, [])
            before = len(rows)
            self._mem[user_id] = [r for r in rows
                                  if not (r["confidence"] < 0.85 and r["last_seen_at"] < cutoff)]
            return before - len(self._mem[user_id])
        try:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "DELETE FROM profile_item WHERE user_id=$1 AND confidence < 0.85"
                    " AND origin='inferred' AND status <> 'active'"
                    " AND last_seen_at < now() - make_interval(days => $2)", user_id, days)
            tail = str(res).split()[-1]
            return int(tail) if tail.isdigit() else 0
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_decay_failed", error=str(exc))
            return 0


_STORE: ProfileStore | None = None


def get_profile_store() -> ProfileStore:
    global _STORE
    if _STORE is None:
        _STORE = ProfileStore()
    return _STORE


# ---------- 面向生成/检索的投影 ----------
def _is_active(it: dict) -> bool:
    return (it.get("status") or "active") == "active"


def hard_exclusions(items: list[dict]) -> list[str]:
    """忌口 + 过敏 → 检索过滤与提示。

    只有「用户确认过」的条目才真的参与过滤：过敏也算确认（过敏是从用户原话里抽的，
    且后果最重，宁可从严）；系统推测但还没被点头的忌口不参与过滤，交给提示词软提醒。
    """
    out: list[str] = []
    for it in items:
        if not _is_active(it):
            continue
        kind = it.get("kind")
        origin = it.get("origin", "manual")
        if kind == "allergy" or (kind == "dislike" and origin == "manual"):
            v = it.get("value") or it.get("norm")
            if v and v not in out:
                out.append(v)
    return out


def pending_notes(items: list[dict]) -> list[str]:
    """推测出来、还没确认的忌口：不参与过滤，但要在回答里轻提醒一句。"""
    return [str(it.get("value")) for it in items
            if it.get("origin") == "inferred" and not _is_active(it)
            and it.get("kind") in ("dislike", "allergy") and it.get("value")]


def profile_prompt(items: list[dict]) -> str:
    if not items:
        return ""
    buckets: dict[str, list[str]] = {}
    guessed: list[str] = []
    for it in items:
        v = it.get("value", "")
        if not v:
            continue
        if it.get("origin") == "inferred" and not _is_active(it):
            # 未确认的忌口/过敏统一走 pending_notes（只软提醒、不参与过滤）
            if it.get("kind") in ("dislike", "allergy"):
                continue
            guessed.append(v)
            continue
        buckets.setdefault(it.get("kind", ""), []).append(v)
    parts = []
    for kind in ("allergy", "dislike", "diet", "like", "cuisine"):
        vals = buckets.get(kind, [])
        if vals:
            parts.append(f"{KIND_LABEL.get(kind, kind)}：{'、'.join(vals[:8])}")
    pending = pending_notes(items)
    if pending:
        parts.append(f"（以下忌口是我从过往对话里猜的、用户还没确认，只作轻提醒、不要当成硬限制："
                     f"{'、'.join(pending[:6])}）")
    if guessed:
        parts.append(f"（以下是我从过往对话里猜的、用户还没确认，只作倾向参考、不要当成硬限制："
                     f"{'、'.join(guessed[:6])}）")
    return "；".join(parts)
