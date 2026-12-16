"""结构化查询工具（规格 11.4 / T19）：只跑模板，表白名单，行数上限，注入拒绝。

配置来自 config/routing.yaml 的 routing.sql.*（白名单 / 行数 / 超时）。
pantry / meal_history 按 user_id 隔离（C 端多租户口径），price_snapshot 为公共参考表。
"""
from __future__ import annotations

import asyncio
import re

from ..common.errors import ESQLRejected
from ..common.logging import get_logger
from ..common.models import ToolResult
from ..settings import get_settings
from .registry import Tool

log = get_logger("tools.sql")

_DANGEROUS = (";", "--", "drop", "delete", "update", "insert", "alter", "/*", "xp_")
_DEFAULT_WHITELIST = ("meal_history", "pantry", "price_snapshot")
_TEMPLATES = {
    "pantry_lookup": ("pantry",
                      "SELECT item, quantity, unit FROM pantry "
                      "WHERE user_id = :uid AND item ILIKE :kw ORDER BY item LIMIT :lim"),
    "price_lookup": ("price_snapshot",
                     "SELECT item, price, source FROM price_snapshot "
                     "WHERE item ILIKE :kw ORDER BY price LIMIT :lim"),
    "meal_history": ("meal_history",
                     "SELECT dish_id, cooked_at FROM meal_history "
                     "WHERE user_id = :uid ORDER BY cooked_at DESC LIMIT :lim"),
}

_DDL = (
    """CREATE TABLE IF NOT EXISTS pantry (
        user_id  TEXT NOT NULL,
        item     TEXT NOT NULL,
        quantity DOUBLE PRECISION NOT NULL DEFAULT 0,
        unit     TEXT NOT NULL DEFAULT '份',
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (user_id, item)
    )""",
    """CREATE TABLE IF NOT EXISTS price_snapshot (
        item   TEXT PRIMARY KEY,
        price  DOUBLE PRECISION NOT NULL,
        source TEXT NOT NULL DEFAULT ''
    )""",
    """CREATE TABLE IF NOT EXISTS meal_history (
        id        BIGSERIAL PRIMARY KEY,
        user_id   TEXT NOT NULL,
        dish_id   TEXT NOT NULL,
        cooked_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_meal_history_user ON meal_history(user_id, cooked_at DESC)",
)
_TABLES_READY = False

# 问句里常见的口水词，去掉后剩下的就是食材/菜名关键词
_STOP = re.compile(r"(我家有|家里有|我家里有|库存|还有|有|价格|多少钱|成本|采购|的|吗|呢|啊|吧|？|\?|，|,|。|\s)")


def _sql_cfg() -> dict:
    s = get_settings()
    return ((s.routing_cfg.get("sql") or {}) if s.routing_cfg else {})


def pick_template(query: str) -> str:
    """按问句意图挑模板：价格/成本 → 价格表，其余默认库存/历史。"""
    q = query or ""
    if any(w in q for w in ("价格", "多少钱", "成本", "采购")):
        return "price_lookup"
    if any(w in q for w in ("做过", "上次", "历史", "吃过")):
        return "meal_history"
    return "pantry_lookup"


def extract_keyword(query: str, ingredients: list[str] | None = None) -> str:
    """优先用意图抽取到的食材；否则从问句里剥掉口水词。"""
    for ing in ingredients or []:
        if ing and len(str(ing)) <= 10:
            return str(ing)
    core = _STOP.sub("", query or "").strip()
    return core[:12]


class SqlQueryTool(Tool):
    name = "sql_query"
    description = "查询家庭库存/价格/历史的结构化表，仅支持预定义模板"

    async def run(self, template: str = "", keyword: str = "", user_id: str = "anon",
                  query: str = "", **_: object) -> ToolResult:
        s = get_settings()
        cfg = _sql_cfg()
        whitelist = set(cfg.get("table_whitelist") or _DEFAULT_WHITELIST)
        row_limit = max(1, int(cfg.get("row_limit", 100)))
        timeout_s = max(0.2, float(cfg.get("timeout_s", 3)))
        if not template:
            template = pick_template(query)
        if template not in _TEMPLATES:
            return ToolResult(ok=False, error_type="E_SQL_REJECTED",
                              message=f"不支持的模板: {template}")
        table, sql = _TEMPLATES[template]
        if any(t in sql.lower() for t in _DANGEROUS):
            raise ESQLRejected("SQL 包含危险关键字")
        if table not in whitelist:
            raise ESQLRejected(f"表不在白名单: {table}")
        if not keyword and template != "meal_history":
            keyword = extract_keyword(query)
        try:
            rows = await asyncio.wait_for(
                _run(sql, {"uid": user_id, "kw": f"%{keyword}%", "lim": row_limit},
                     s, row_limit),
                timeout=timeout_s)
            return ToolResult(ok=True, data={"rows": rows, "table": table,
                                             "template": template, "keyword": keyword},
                              message=f"返回 {len(rows)} 行")
        except Exception as exc:  # noqa: BLE001
            log.warning("sql_query_degraded", template=template, error=str(exc)[:120])
            return ToolResult(ok=True, data={"rows": [], "table": table,
                                             "template": template, "degraded": True},
                              message=f"数据库不可用，降级返回空: {exc}")


async def _ensure_tables(conn) -> None:
    global _TABLES_READY
    if _TABLES_READY:
        return
    from sqlalchemy import text
    for ddl in _DDL:
        await conn.execute(text(ddl))
    await conn.commit()
    _TABLES_READY = True


async def _run(sql: str, params: dict, s, row_limit: int = 100) -> list[dict]:
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine
    engine = create_async_engine(s.pg_dsn)
    try:
        async with engine.connect() as conn:
            await _ensure_tables(conn)
            result = await conn.execute(text(sql), params)
            rows = [dict(r._mapping) for r in result.fetchmany(row_limit)]
        return rows
    finally:
        await engine.dispose()
