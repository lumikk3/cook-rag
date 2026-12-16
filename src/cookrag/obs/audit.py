"""审计日志（P4）：谁、什么时候、对什么、做了什么、结果如何。

和「应用日志」的区别，落在这几条上：
1. 审计只 append：PG 表上装了 BEFORE UPDATE/DELETE 触发器，改历史和删历史都会直接报错；
   磁盘侧只以追加模式写 JSONL，不重写旧文件。
2. 审计记录的是**行为**（登录、发问、改口味、掷骰子、导出），不是调试信息；
   正文不入库，只记长度和哈希前缀，避免把用户隐私再抄一遍。
3. 每条都有 trace_id，能和链路日志对上；按 uid 分区落在 data/tenants/<uid>/audit/。
4. 结果三态 ok / denied / error，配套 http 状态码与耗时，方便做「谁在刷接口」的排查。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from ..common.logging import get_logger
from ..security.accounts import tenant_dir
from ..settings import get_settings

log = get_logger("obs.audit")

_DDL = (
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id         BIGSERIAL PRIMARY KEY,
        ts         TIMESTAMPTZ NOT NULL DEFAULT now(),
        uid        TEXT NOT NULL,
        action     TEXT NOT NULL,
        target     TEXT NOT NULL DEFAULT '',
        result     TEXT NOT NULL DEFAULT 'ok',
        status_code INTEGER,
        latency_ms INTEGER,
        ip         TEXT NOT NULL DEFAULT '',
        ua         TEXT NOT NULL DEFAULT '',
        trace_id   TEXT NOT NULL DEFAULT '',
        detail     JSONB NOT NULL DEFAULT '{}'::jsonb
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_uid_ts ON audit_log(uid, ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_audit_action_ts ON audit_log(action, ts DESC)",
    """
    CREATE OR REPLACE FUNCTION cookrag_audit_append_only() RETURNS trigger AS $fn$
    BEGIN
        RAISE EXCEPTION 'audit_log is append-only: update/delete is not allowed';
    END;
    $fn$ LANGUAGE plpgsql
    """,
)

_TRIGGER = """
DO $do$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'trg_audit_append_only') THEN
        CREATE TRIGGER trg_audit_append_only
        BEFORE UPDATE OR DELETE ON audit_log
        FOR EACH ROW EXECUTE FUNCTION cookrag_audit_append_only();
    END IF;
END
$do$
"""


class AuditService:
    def __init__(self) -> None:
        self.pool: Any = None
        self.degraded = False
        self.ready = False
        self._lock = asyncio.Lock()
        self._mem: list[dict] = []
        self._dedupe: dict[str, float] = {}

    async def _get_pool(self):
        if self.degraded:
            return None
        if self.pool is not None and self.ready:
            return self.pool
        async with self._lock:
            if self.pool is None:
                try:
                    import asyncpg

                    dsn = get_settings().pg_dsn.replace("+asyncpg", "")
                    self.pool = await asyncio.wait_for(
                        asyncpg.create_pool(dsn, min_size=1, max_size=4), 5)
                except Exception as exc:  # noqa: BLE001
                    log.warning("audit_pg_unavailable_degraded", error=str(exc)[:160])
                    self.degraded = True
                    return None
            if not self.ready:
                try:
                    for ddl in _DDL:
                        await self.pool.execute(ddl)
                    await self.pool.execute(_TRIGGER)
                    self.ready = True
                except Exception as exc:  # noqa: BLE001
                    log.warning("audit_ddl_failed_degraded", error=str(exc)[:160])
                    self.degraded = True
                    return None
        return self.pool

    @staticmethod
    def _write_jsonl(uid: str, row: dict) -> None:
        try:
            root: Path = tenant_dir(uid) / "audit"
            name = time.strftime("%Y-%m") + ".jsonl"
            with (root / name).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("audit_jsonl_failed", error=str(exc)[:120])

    async def record(self, *, uid: str, action: str, target: str = "", result: str = "ok",
                     status_code: int | None = None, latency_ms: int | None = None,
                     ip: str = "", ua: str = "", trace_id: str = "",
                     detail: dict | None = None) -> None:
        # 同一个请求可能既被中间件记一次、又被路由记一次（后者细节更全）；
        # 用 (trace_id, action) 去重，保证一次操作只留一条，避免审计里出现双胞胎。
        if trace_id:
            key = f"{trace_id}|{action}"
            now = time.time()
            if key in self._dedupe and now - self._dedupe[key] < 30:
                return
            self._dedupe[key] = now
            if len(self._dedupe) > 2000:
                self._dedupe = {k: v for k, v in self._dedupe.items() if now - v < 30}
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "uid": uid or "anon",
            "action": action,
            "target": target[:200],
            "result": result,
            "status_code": status_code,
            "latency_ms": latency_ms,
            "ip": ip[:64],
            "ua": ua[:200],
            "trace_id": trace_id,
            "detail": detail or {},
        }
        pool = await self._get_pool()
        if pool is None:
            self._mem.append(row)
            self._mem = self._mem[-500:]
        else:
            try:
                async with pool.acquire() as conn:
                    await conn.execute(
                        "INSERT INTO audit_log (uid, action, target, result, status_code,"
                        " latency_ms, ip, ua, trace_id, detail)"
                        " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::jsonb)",
                        row["uid"], action, row["target"], result, status_code, latency_ms,
                        row["ip"], row["ua"], trace_id,
                        json.dumps(detail or {}, ensure_ascii=False))
            except Exception as exc:  # noqa: BLE001
                log.warning("audit_insert_failed", error=str(exc)[:160])
                self._mem.append(row)
                self._mem = self._mem[-500:]
        await asyncio.to_thread(self._write_jsonl, str(row["uid"]), row)

    async def list(self, uid: str, *, action: str | None = None, result: str | None = None,
                   limit: int = 100, offset: int = 0) -> list[dict]:
        pool = await self._get_pool()
        if pool is None:
            rows = [r for r in reversed(self._mem) if r["uid"] == uid]
            if action:
                rows = [r for r in rows if r["action"].startswith(action)]
            if result:
                rows = [r for r in rows if r["result"] == result]
            return rows[offset:offset + limit]
        sql = ("SELECT id, ts, uid, action, target, result, status_code, latency_ms, ip, ua,"
               " trace_id, detail FROM audit_log WHERE uid=$1")
        args: list[Any] = [uid]
        if action:
            args.append(f"{action}%")
            sql += f" AND action LIKE ${len(args)}"
        if result:
            args.append(result)
            sql += f" AND result = ${len(args)}"
        args.extend([limit, offset])
        sql += f" ORDER BY ts DESC, id DESC LIMIT ${len(args) - 1} OFFSET ${len(args)}"
        async with pool.acquire() as conn:
            recs = await conn.fetch(sql, *args)
        out = []
        for r in recs:
            d = dict(r)
            if hasattr(d["ts"], "isoformat"):
                d["ts"] = d["ts"].isoformat()
            if isinstance(d["detail"], str):
                try:
                    d["detail"] = json.loads(d["detail"])
                except json.JSONDecodeError:
                    d["detail"] = {}
            out.append(d)
        return out

    async def stats(self, uid: str) -> dict:
        pool = await self._get_pool()
        if pool is None:
            rows = [r for r in self._mem if r["uid"] == uid]
            return {"total": len(rows), "by_action": {}, "by_result": {}}
        async with pool.acquire() as conn:
            total = int(await conn.fetchval(
                "SELECT count(*) FROM audit_log WHERE uid=$1", uid) or 0)
            acts = await conn.fetch(
                "SELECT action, count(*) AS n FROM audit_log WHERE uid=$1"
                " GROUP BY action ORDER BY n DESC LIMIT 12", uid)
            res = await conn.fetch(
                "SELECT result, count(*) AS n FROM audit_log WHERE uid=$1 GROUP BY result", uid)
        return {"total": total,
                "by_action": {r["action"]: int(r["n"]) for r in acts},
                "by_result": {r["result"]: int(r["n"]) for r in res}}


_SERVICE: AuditService | None = None


def get_audit_service() -> AuditService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = AuditService()
    return _SERVICE


# ---------- 行为命名：把 URL 翻译成「人话动作」 ----------
_ACTION_MAP = [
    ("POST", r"^/v1/auth/register$", "auth.register"),
    ("POST", r"^/v1/auth/login$", "auth.login"),
    ("POST", r"^/v1/auth/refresh$", "auth.refresh"),
    ("POST", r"^/v1/auth/claim-anon$", "auth.claim_anon"),
    ("POST", r"^/v1/chat$", "chat.ask"),
    ("POST", r"^/v1/vision/search$", "chat.ask_with_image"),
    ("POST", r"^/v1/vision/analyze$", "vision.analyze"),
    ("PUT", r"^/v1/sessions/[^/]+$", "session.save"),
    ("DELETE", r"^/v1/sessions/[^/]+$", "session.delete"),
    ("POST", r"^/v1/profile$", "taste.add_manual"),
    ("POST", r"^/v1/profile/decide$", "taste.decide"),
    ("POST", r"^/v1/profile/consolidate$", "taste.consolidate"),
    ("POST", r"^/v1/profile/forget$", "taste.forget"),
    ("DELETE", r"^/v1/profile/item/[^/]+$", "taste.delete_item"),
    ("POST", r"^/v1/meal-spin/spin$", "meal.spin"),
    ("GET", r"^/v1/meal-spin/questions$", "meal.questions"),
    ("GET", r"^/v1/audit$", "audit.read"),
    ("GET", r"^/v1/audit/stats$", "audit.stats"),
    # 读操作也起个别名，别在审计里显示成 "get /v1/sessions" 这种半截日志
    ("GET", r"^/v1/auth/me$", "auth.me"),
    ("GET", r"^/v1/sessions$", "session.list"),
    ("GET", r"^/v1/sessions/[^/]+$", "session.read"),
    ("GET", r"^/v1/profile$", "taste.read"),
    ("GET", r"^/v1/me/overview$", "me.overview"),
    ("POST", r"^/v1/profile/decay$", "taste.decay"),
    ("GET", r"^/v1/library", "library.read"),
    ("GET", r"^/v1/trace", "trace.read"),
]


def action_of(method: str, path: str) -> str:
    import re

    for m, pattern, name in _ACTION_MAP:
        if method == m and re.match(pattern, path):
            return name
    return f"{method.lower()} {path}"


def result_of(status_code: int) -> str:
    if status_code in (401, 403):
        return "denied"
    if status_code >= 400:
        return "error"
    return "ok"
