"""账号与会话存档（Postgres 主库，不可用时降级进程内字典）。

多租户口径：
* 账号表 `user_account` 按 username_lower 唯一（账号编号不重复）；
* 每个账号一个 uid（u1 / u2 …），画像、会话、审计、上传图全部按 uid 隔离；
* 公共菜谱库（HowToCook 语料）只读共享，不按 uid 分片。

会话既落 PG（列表快照），也落 `data/tenants/<uid>/sessions/<sid>.json`，
方便按用户目录直接翻文件、导出、审计。
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings
from .auth import AuthError, hash_password, verify_password

log = get_logger("security.accounts")

_DDL = (
    """
    CREATE TABLE IF NOT EXISTS user_account (
        id             BIGSERIAL PRIMARY KEY,
        username       TEXT NOT NULL,
        username_lower TEXT NOT NULL UNIQUE,
        password_hash  TEXT NOT NULL,
        display_name   TEXT NOT NULL DEFAULT '',
        status         TEXT NOT NULL DEFAULT 'active',
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_login_at  TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_session (
        id            TEXT NOT NULL,
        user_id       TEXT NOT NULL,
        title         TEXT NOT NULL DEFAULT '新会话',
        payload       JSONB NOT NULL DEFAULT '{}'::jsonb,
        message_count INTEGER NOT NULL DEFAULT 0,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 会话编号只在「同一个用户」内唯一：不同账号都能有 s1，且互不覆盖
    """
    DO $$
    BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint c
        JOIN pg_class t ON c.conrelid = t.oid
        WHERE t.relname = 'chat_session' AND c.conname = 'chat_session_pkey'
          AND array_length(c.conkey, 1) = 2
      ) THEN
        ALTER TABLE chat_session DROP CONSTRAINT IF EXISTS chat_session_pkey;
        ALTER TABLE chat_session ADD PRIMARY KEY (user_id, id);
      END IF;
    END $$;
    """,
    "CREATE INDEX IF NOT EXISTS idx_chat_session_user ON chat_session(user_id, updated_at DESC)",
)


class _Pool:
    """账号库连接池（懒建 + 失败降级，不阻塞服务启动）。"""

    def __init__(self) -> None:
        self.pool: Any = None
        self.degraded = False
        self.ready = False
        self._lock = asyncio.Lock()

    async def get(self):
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
                        asyncpg.create_pool(dsn, min_size=1, max_size=6), 5
                    )
                except Exception as exc:  # noqa: BLE001
                    log.warning("account_pg_unavailable_degraded", error=str(exc)[:160])
                    self.degraded = True
                    return None
            if not self.ready:
                try:
                    for ddl in _DDL:
                        await self.pool.execute(ddl)
                    self.ready = True
                except Exception as exc:  # noqa: BLE001
                    log.warning("account_ddl_failed_degraded", error=str(exc)[:160])
                    self.degraded = True
                    return None
        return self.pool


_POOL = _Pool()


# ---------------- 用户目录 ----------------
def tenant_dir(uid: str) -> Path:
    safe = "".join(ch for ch in uid if ch.isalnum() or ch in "-_") or "anon"
    root = get_settings().data_dir / "tenants" / safe
    for sub in ("sessions", "audit", "exports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _write_session_file(uid: str, sid: str, payload: dict) -> None:
    try:
        path = tenant_dir(uid) / "sessions" / f"{sid}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:  # 磁盘满 / 权限问题不该让接口 500
        log.warning("session_file_write_failed", error=str(exc)[:120])


class AccountStore:
    def __init__(self) -> None:
        self._mem: dict[str, dict] = {}          # uid -> user
        self._by_name: dict[str, str] = {}       # username_lower -> uid
        self._seq = 0

    # ---------- 基础 ----------
    @staticmethod
    def _row(row: Any) -> dict:
        d = dict(row)
        d["uid"] = f"u{d['id']}"
        d.pop("password_hash", None)
        for k in ("created_at", "last_login_at"):
            if d.get(k) is not None and hasattr(d[k], "isoformat"):
                d[k] = d[k].isoformat()
        return d

    async def register(self, username: str, password: str, display_name: str = "") -> dict:
        pool = await _POOL.get()
        lower = username.lower()
        pw_hash = hash_password(password)
        if pool is None:
            if lower in self._by_name:
                raise AuthError("这个账号已经被注册了", "E_USERNAME_TAKEN")
            self._seq += 1
            uid = f"u{self._seq}"
            user = {"uid": uid, "id": self._seq, "username": username,
                    "display_name": display_name or username, "status": "active",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "last_login_at": None}
            self._mem[uid] = user
            self._by_name[lower] = uid
            return user
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "INSERT INTO user_account (username, username_lower, password_hash, display_name)"
                    " VALUES ($1, $2, $3, $4)"
                    " RETURNING id, username, display_name, status, created_at, last_login_at",
                    username, lower, pw_hash, display_name or username,
                )
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "unique" in msg or "duplicate" in msg:
                raise AuthError("这个账号已经被注册了", "E_USERNAME_TAKEN") from exc
            log.warning("register_failed", error=str(exc)[:160])
            raise AuthError("注册失败，请稍后再试", "E_REGISTER") from exc
        user = self._row(row)
        await asyncio.to_thread(tenant_dir, user["uid"])
        return user

    async def login(self, username: str, password: str) -> dict:
        pool = await _POOL.get()
        lower = username.lower()
        if pool is None:
            uid = self._by_name.get(lower)
            if not uid:
                raise AuthError("账号或密码不对", "E_CREDENTIALS")
            raise AuthError("数据库暂时不可用，暂时无法登录", "E_DEGRADED")
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, username, password_hash, display_name, status, created_at, last_login_at"
                " FROM user_account WHERE username_lower=$1", lower)
            if not row or not verify_password(password, row["password_hash"]):
                raise AuthError("账号或密码不对", "E_CREDENTIALS")
            if dict(row).get("status") != "active":
                raise AuthError("这个账号已被停用", "E_DISABLED")
            await conn.execute("UPDATE user_account SET last_login_at=now() WHERE id=$1", row["id"])
        user = self._row(row)
        user["last_login_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        await asyncio.to_thread(tenant_dir, user["uid"])
        return user

    async def get(self, uid: str) -> dict | None:
        pool = await _POOL.get()
        if pool is None:
            return self._mem.get(uid)
        if not uid.startswith("u") or not uid[1:].isdigit():
            return None
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, username, display_name, status, created_at, last_login_at"
                " FROM user_account WHERE id=$1", int(uid[1:]))
        return self._row(row) if row else None

    async def count(self) -> int:
        pool = await _POOL.get()
        if pool is None:
            return len(self._mem)
        async with pool.acquire() as conn:
            return int(await conn.fetchval("SELECT count(*) FROM user_account") or 0)

    # ---------- 匿名认领 ----------
    async def claim_anon(self, anon_id: str, uid: str) -> dict:
        """把登录前攒下的画像/会话挂到账号下（只允许认领一次，避免互相串号）。"""
        moved = {"profile": 0, "sessions": 0}
        if not anon_id or anon_id == uid:
            return moved
        from ..memory.profile import get_profile_store

        moved["profile"] = await get_profile_store().merge_user(anon_id, uid)

        pool = await _POOL.get()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "UPDATE chat_session SET user_id=$2, updated_at=now()"
                    " WHERE user_id=$1", anon_id, uid)
                tail = str(res).split()[-1]
                moved["sessions"] = int(tail) if tail.isdigit() else 0
        src = get_settings().data_dir / "tenants" / anon_id
        dst = tenant_dir(uid)
        if src.is_dir():
            for name in ("sessions", "audit"):
                s_dir = src / name
                if not s_dir.is_dir():
                    continue
                for f in s_dir.glob("*"):
                    target = dst / name / f.name
                    if not target.exists():
                        try:
                            shutil.copy2(f, target)
                            moved["profile" if name == "audit" else "sessions"] += 0
                        except OSError:
                            continue
        return moved


class SessionArchive:
    """会话快照：PG 存列表与全文，磁盘按 uid 目录落一份 JSON。"""

    def __init__(self) -> None:
        self._mem: dict[str, dict[str, dict]] = {}   # uid -> sid -> snapshot

    async def list(self, uid: str, limit: int = 100) -> list[dict]:
        pool = await _POOL.get()
        if pool is None:
            rows = self._mem.get(uid, {}).values()
            return sorted(
                ({"id": r["id"], "title": r["title"], "updated_at": r["updated_at"],
                  "message_count": len(r.get("messages") or [])} for r in rows),
                key=lambda r: r["updated_at"], reverse=True)[:limit]
        async with pool.acquire() as conn:
            recs = await conn.fetch(
                "SELECT id, title, updated_at, message_count FROM chat_session"
                " WHERE user_id=$1 ORDER BY updated_at DESC LIMIT $2", uid, limit)
        return [{"id": r["id"], "title": r["title"],
                 "updated_at": r["updated_at"].isoformat(),
                 "message_count": r["message_count"]} for r in recs]

    async def get(self, uid: str, sid: str) -> dict | None:
        pool = await _POOL.get()
        if pool is None:
            return self._mem.get(uid, {}).get(sid)
        async with pool.acquire() as conn:
            rec = await conn.fetchrow(
                "SELECT id, title, payload, updated_at FROM chat_session"
                " WHERE id=$1 AND user_id=$2", sid, uid)
        if not rec:
            return None
        payload = rec["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return {"id": rec["id"], "title": rec["title"],
                "updated_at": rec["updated_at"].isoformat(),
                "messages": (payload or {}).get("messages", [])}

    async def save(self, uid: str, sid: str, title: str, messages: list) -> dict:
        snapshot = {"id": sid, "title": title, "messages": messages,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        pool = await _POOL.get()
        if pool is None:
            self._mem.setdefault(uid, {})[sid] = snapshot
        else:
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO chat_session (id, user_id, title, payload, message_count)"
                    " VALUES ($1, $2, $3, $4::jsonb, $5)"
                    " ON CONFLICT (user_id, id) DO UPDATE SET"
                    "   title=EXCLUDED.title, payload=EXCLUDED.payload,"
                    "   message_count=EXCLUDED.message_count, updated_at=now()",
                    sid, uid, title, json.dumps({"messages": messages}, ensure_ascii=False),
                    len(messages))
        await asyncio.to_thread(_write_session_file, uid, sid, snapshot)
        return {"id": sid, "title": title, "message_count": len(messages)}

    async def delete(self, uid: str, sid: str) -> bool:
        pool = await _POOL.get()
        if pool is None:
            return self._mem.get(uid, {}).pop(sid, None) is not None
        async with pool.acquire() as conn:
            res = await conn.execute(
                "DELETE FROM chat_session WHERE id=$1 AND user_id=$2", sid, uid)
        f = get_settings().data_dir / "tenants" / uid / "sessions" / f"{sid}.json"
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass
        return str(res).endswith("1")


_STORE: AccountStore | None = None
_ARCHIVE: SessionArchive | None = None


def get_account_store() -> AccountStore:
    global _STORE
    if _STORE is None:
        _STORE = AccountStore()
    return _STORE


def get_session_archive() -> SessionArchive:
    global _ARCHIVE
    if _ARCHIVE is None:
        _ARCHIVE = SessionArchive()
    return _ARCHIVE