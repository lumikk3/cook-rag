"""长期画像存储（P3/P4）：Postgres 为主，不可用时降级进程内字典。

一条偏好 = (user_id, kind, norm) 唯一。重复提到只提升 confidence / hits / last_seen，
保证「说过三次的口味」比「只提过一次的」更可信，也避免同义重复（西红柿 vs 番茄）。
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings
from .candidate import clean_evidence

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

# 「别再提」之后又提到它几次，才值得弹「要解除吗」；说「别再提」本身不算
UNBAN_HITS = 2
_SKIP_MENTION = re.compile(r"(别再提|别再猜|别再推|不要再提|不用再提)")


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


def _next_counters(prev: dict | None, confidence: float, evidence: str) -> tuple[float, int]:
    """同一条证据重复写入不涨 hits/置信度。

    DECISION: 原先每次 upsert 都 hits+1、confidence+0.05。跨会话沉淀每点一次
    「再猜一次」都会把同一批候选再写一遍，于是「出现 3 次」「把握 95%」反映的是
    按钮点了几次，不是用户说过几次。现在只有换了一句新的用户原话才计数。
    """
    if prev is None:
        return confidence, 1
    prev_evidence = (prev.get("evidence") or "").strip()
    if evidence and evidence == prev_evidence:
        return float(prev.get("confidence") or confidence), int(prev.get("hits") or 1)
    base = max(float(prev.get("confidence") or confidence), float(confidence))
    return min(1.0, base + 0.05), int(prev.get("hits") or 1) + 1


def _next_status(prev: dict | None, origin: str, status: str, evidence: str = "") -> str:
    """手填总是 active；推断条目没被表态过就保持 pending，只有过敏能直接升级。

    「才不是」不是死刑：用户换了另一句原话再提到它时，回落到 pending 重新待确认；
    「别再提」是死刑，除非用户手填，否则一直沉默。
    """
    if origin == "manual":
        return "active"
    if prev is None:
        return status or "pending"
    current = prev.get("status") or "active"
    if current == "pending" and status == "active":
        return "active"
    if current == "rejected" and evidence and evidence != (prev.get("evidence") or ""):
        return "pending"
    return current


def _revived(prev: dict | None, origin: str, evidence: str) -> bool:
    """被否掉之后又换了一句新原话：按「重新认识你」处理，置信度与次数归零重算。"""
    return bool(
        prev and origin != "manual" and prev.get("status") == "rejected"
        and evidence and evidence != (prev.get("evidence") or "")
    )


def _hurt_by_rejected(evidence: str, norm: str,
                      rejected_ev: dict[str, set[str]]) -> bool:
    """A2 连坐：这句话已经被用来否掉别的候选，就不再给新候选加分。

    典型场景：用户把「鸭肉」这条否了，依据是「我想吃鸭子，要怎么做」；如果
    同一句还能把「鸭子」顶到 80%，那条否掉的意见等于没生效。
    """
    if not evidence:
        return False
    owners = rejected_ev.get(evidence) or set()
    return bool(owners) and norm not in owners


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
    # 「别再提」有期限：到期自动回到待确认，口味会变，禁令不该永久
    "ALTER TABLE profile_item ADD COLUMN IF NOT EXISTS muted_until TIMESTAMPTZ",
    # 叫停之后用户又提到它几次：达到阈值就弹「要解除吗」，不自动恢复
    "ALTER TABLE profile_item ADD COLUMN IF NOT EXISTS mute_hits INTEGER NOT NULL DEFAULT 0",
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
                   "       origin, status, decided_at, muted_until, mute_hits,"
                   "       created_at, last_seen_at"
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
                for key in ("created_at", "last_seen_at", "decided_at", "muted_until"):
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

    async def muted_terms(self, user_id: str) -> list[str]:
        """「别再提」的词表（归一化值），给候选生成和推荐排除用。

        过期的叫停不再算数（expire_mutes 会把它们放回 pending），这里再兜一层。
        """
        out: list[str] = []
        for it in await self.list_items(user_id):
            if it.get("status") != "muted" or mute_expired(it):
                continue
            norm = it.get("norm") or normalize(it.get("value", ""))
            if norm and norm not in out:
                out.append(norm)
        return out

    async def expire_mutes(self, user_id: str) -> int:
        """把到期的「别再提」放回待确认：记忆里不该有永久的禁令。

        老数据（加 muted_until 之前点的「别再提」）没有到期时间，这里按
        decided_at（没有就用现在）补一个，避免它们变成永久禁令。
        """
        ttl_days = get_settings().profile_mute_ttl_days
        pool = await self._get_pool()
        if pool is None:
            n = 0
            now = time.time()
            for r in self._mem.get(user_id, []):
                if r.get("status") != "muted":
                    continue
                if r.get("muted_until") is None:
                    r["muted_until"] = float(r.get("decided_at") or now) + ttl_days * 86400
                if float(r["muted_until"]) < now:
                    r["status"] = "pending"
                    r["muted_until"] = None
                    n += 1
            return n
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    "UPDATE profile_item SET muted_until ="
                    " COALESCE(decided_at, now()) + make_interval(days => $2)"
                    " WHERE user_id=$1 AND status='muted' AND muted_until IS NULL",
                    user_id, ttl_days)
                res = await conn.execute(
                    "UPDATE profile_item SET status='pending', muted_until=NULL"
                    " WHERE user_id=$1 AND status='muted'"
                    " AND muted_until IS NOT NULL AND muted_until < now()", user_id)
            tail = str(res).split()[-1]
            return int(tail) if tail.isdigit() else 0
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_expire_mutes_failed", error=str(exc)[:120])
            return 0

    # ---------- 写 ----------
    async def upsert_items(self, user_id: str, items: list[dict],
                           source: str = "", evidence: str = "",
                           origin: str = "manual", status: str = "active") -> list[dict]:
        """items: [{kind, value, confidence?, evidence?, status?}]，按 (kind, norm) 去重。

        DECISION: evidence 下沉到条目级。原先整批共用一个 evidence，跨会话沉淀一次写
        8 条候选时，8 张卡片的「依据」都会变成第一条那句原话（用户看到的就是
        「所有猜测的依据都是我今天想吃牛肉」）。方法级 evidence 只作兜底默认值。

        origin=manual 表示用户自己定的（会覆盖同名的推测条目且总是 active），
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
                "evidence": clean_evidence(str(it.get("evidence") or evidence)),
                "origin": str(it.get("origin") or origin),
                "status": str(it.get("status") or status),
            })
        if not clean:
            return []

        pool = await self._get_pool()
        if pool is None:
            return self._upsert_mem(user_id, clean, source, evidence, origin, status)

        sql_prev = ("SELECT confidence, hits, evidence, origin, status FROM profile_item"
                    " WHERE user_id=$1 AND kind=$2 AND norm=$3")
        sql_rejected = ("SELECT norm, evidence FROM profile_item"
                        " WHERE user_id=$1 AND status='rejected' AND evidence <> ''")
        sql = """
        INSERT INTO profile_item (user_id, kind, value, norm, confidence, source, evidence,
                                  origin, status, hits)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
        ON CONFLICT (user_id, kind, norm) DO UPDATE SET
            value        = EXCLUDED.value,
            confidence   = EXCLUDED.confidence,
            hits         = EXCLUDED.hits,
            last_seen_at = now(),
            source       = CASE WHEN EXCLUDED.source <> '' THEN EXCLUDED.source ELSE profile_item.source END,
            evidence     = CASE WHEN EXCLUDED.evidence <> '' THEN EXCLUDED.evidence ELSE profile_item.evidence END,
            origin       = CASE WHEN EXCLUDED.origin = 'manual' THEN 'manual' ELSE profile_item.origin END,
            status       = EXCLUDED.status
        RETURNING id, kind, value, norm, confidence, hits, origin, status
        """
        out = []
        try:
            async with pool.acquire() as conn:
                rejected_ev: dict[str, set[str]] = {}
                for row in await conn.fetch(sql_rejected, user_id):
                    rejected_ev.setdefault(row["evidence"], set()).add(row["norm"])
                for c in clean:
                    prev = await conn.fetchrow(sql_prev, user_id, c["kind"], c["norm"])
                    prev = dict(prev) if prev else None
                    blocked = _hurt_by_rejected(c["evidence"], c["norm"], rejected_ev)
                    conf, hits = _next_counters(prev, c["confidence"], c["evidence"])
                    if _revived(prev, c["origin"], c["evidence"]):
                        conf, hits = min(0.6, c["confidence"]), 1
                    elif blocked:
                        conf = float((prev or {}).get("confidence") or min(0.45, c["confidence"]))
                        hits = int((prev or {}).get("hits") or 1)
                    # 连坐时不把「被否掉的那句」写成这一条的依据
                    ev_write = (prev.get("evidence") or "") if (blocked and prev) else c["evidence"]
                    row_status = _next_status(prev, c["origin"], c["status"], c["evidence"])
                    rec = await conn.fetchrow(sql, user_id, c["kind"], c["value"], c["norm"],
                                              conf, source, ev_write, c["origin"],
                                              row_status, hits)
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
        rejected_ev: dict[str, set[str]] = {}
        for r in rows:
            if r.get("status") == "rejected" and r.get("evidence"):
                rejected_ev.setdefault(r["evidence"], set()).add(r["norm"])
        out = []
        for c in items:
            ev = c.get("evidence") or clean_evidence(evidence)
            hit = next((r for r in rows if r["kind"] == c["kind"] and r["norm"] == c["norm"]), None)
            blocked = _hurt_by_rejected(ev, c["norm"], rejected_ev)
            if hit:
                conf, hits = _next_counters(hit, c["confidence"], ev)
                if _revived(hit, c["origin"], ev):
                    conf, hits = min(0.6, c["confidence"]), 1
                elif blocked:
                    conf, hits = float(hit["confidence"]), int(hit["hits"])
                hit["confidence"] = conf
                hit["hits"] = hits
                hit["last_seen_at"] = time.time()
                if source:
                    hit["source"] = source
                # 先按「旧证据」算状态：_next_status 要靠旧证据判断是不是换了说法
                hit["status"] = _next_status(hit, c["origin"], c["status"], ev)
                if ev and not blocked:
                    hit["evidence"] = ev
                if c["origin"] == "manual":
                    hit["origin"] = "manual"
            else:
                conf = min(0.45, c["confidence"]) if blocked else c["confidence"]
                self._mem_seq += 1
                hit = {"id": self._mem_seq, "user_id": user_id, "kind": c["kind"],
                       "value": c["value"], "norm": c["norm"], "confidence": conf,
                       "source": source, "evidence": ev, "hits": 1,
                       "origin": c["origin"],
                       "status": _next_status(None, c["origin"], c["status"], ev),
                       "decided_at": None,
                       "created_at": time.time(),
                       "last_seen_at": time.time(),
                       "kind_label": KIND_LABEL.get(c["kind"], c["kind"])}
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

    async def note_muted_mentions(self, user_id: str, query: str) -> list[dict]:
        """记录「叫停之后又提到它」的次数；到阈值返回可确认解除的条目。

        DECISION: 只计数、不自动解禁。用户说「最近想吃鸭肉」可能是改口，
        也可能只是这一顿想吃；让用户点一下才算数（方案 A 的第二出口）。
        """
        if not query or _SKIP_MENTION.search(query):
            return []
        text = re.sub(r"\s+", "", query)
        hits: list[dict] = []
        pool = await self._get_pool()
        if pool is None:
            for r in self._mem.get(user_id, []):
                if r.get("status") != "muted" or mute_expired(r):
                    continue
                term = str(r.get("norm") or r.get("value") or "")
                if term and term in text:
                    r["mute_hits"] = int(r.get("mute_hits") or 0) + 1
                    if r["mute_hits"] >= UNBAN_HITS:
                        hits.append(dict(r))
            return hits
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, kind, value, norm, muted_until FROM profile_item"
                    " WHERE user_id=$1 AND status='muted'", user_id)
                for r in rows:
                    term = str(r["norm"] or r["value"] or "")
                    if not term or term not in text:
                        continue
                    until = r["muted_until"]
                    if until is not None and until < datetime.now(UTC):
                        continue
                    rec = await conn.fetchrow(
                        "UPDATE profile_item SET mute_hits = mute_hits + 1"
                        " WHERE id=$1 RETURNING id, kind, value, norm, muted_until, mute_hits",
                        r["id"])
                    if rec and int(rec["mute_hits"] or 0) >= UNBAN_HITS:
                        d = dict(rec)
                        d["muted_until"] = d["muted_until"].isoformat() if d["muted_until"] else None
                        hits.append(d)
            return hits
        except Exception as exc:  # noqa: BLE001
            log.warning("profile_mute_mention_failed", error=str(exc)[:120])
            return []

    async def decide(self, user_id: str, item_id: int, action: str) -> dict | None:
        """对一条「系统猜的」口味表态。

        accept=确实这样；reject=这条猜错了（日后换说法再提到会重新待确认）；
        mute=这个词别再提（猜和推荐都避开，默认 90 天后自动解除）；
        revive=撤回表态，退回待确认。
        """
        status = {"accept": "active", "reject": "rejected", "mute": "muted",
                  "revive": "pending", "unban": "active",
                  "dismiss_unban": "muted", "keep_mute": "muted"}.get(action)
        if status is None:
            return None
        ttl_days = get_settings().profile_mute_ttl_days
        extend = action in ("mute", "keep_mute")
        keep_until = action == "dismiss_unban"
        pool = await self._get_pool()
        if pool is None:
            for r in self._mem.get(user_id, []):
                if r["id"] == item_id:
                    r["status"] = status
                    r["decided_at"] = time.time()
                    if extend:
                        # 从当前到期时间往后顺延，避免「刚叫停就点继续」被缩短
                        base = max(time.time(), float(r.get("muted_until") or 0))
                        r["muted_until"] = base + ttl_days * 86400
                    elif not keep_until:
                        r["muted_until"] = None
                    r["mute_hits"] = 0
                    return dict(r)
            return None
        try:
            async with pool.acquire() as conn:
                rec = await conn.fetchrow(
                    "UPDATE profile_item SET status=$3, decided_at=now(),"
                    " muted_until = CASE WHEN $4 THEN GREATEST(now(), COALESCE(profile_item.muted_until, now()))"
                    "   + make_interval(days => $5)"
                    "   WHEN $6 THEN profile_item.muted_until ELSE NULL END,"
                    " mute_hits = 0"
                    " WHERE id=$1 AND user_id=$2"
                    " RETURNING id, kind, value, norm, confidence, hits, origin, status,"
                    "           decided_at, muted_until, mute_hits",
                    item_id, user_id, status, extend, ttl_days, keep_until)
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


def mute_expired(item: dict) -> bool:
    """这条「别再提」是否已过期（过期后不再拦猜测，也不再避开推荐）。"""
    until = item.get("muted_until")
    if not until:
        return False
    if isinstance(until, (int, float)):
        return float(until) < time.time()
    try:
        return datetime.fromisoformat(str(until)) < datetime.now(UTC)
    except ValueError:
        return False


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
    """推测出来、还没确认的忌口：不参与过滤，但要在回答里轻提醒一句。

    DECISION: 只认 status='pending'。被否掉/叫停的忌口不该每轮再提醒一次——
    「别再提」之后还阴魂不散，比不猜更烦。
    """
    return [str(it.get("value")) for it in items
            if (it.get("status") or "pending") == "pending"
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
        status = it.get("status") or "active"
        if status in ("rejected", "muted", "expired"):
            continue  # 静默：不生成、不提示、不加权
        if it.get("origin") == "inferred" and status != "active":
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
