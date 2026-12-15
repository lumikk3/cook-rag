"""结构化查询工具（规格 11.4 / T19）：只跑模板，表白名单，行数上限，注入拒绝。"""
from __future__ import annotations

from ..common.errors import ESQLRejected
from ..common.models import ToolResult
from ..settings import get_settings
from .registry import Tool

_DANGEROUS = (";", "--", "drop", "delete", "update", "insert", "alter", "/*", "xp_")
_TEMPLATES = {
    "pantry_lookup": "SELECT item, quantity, unit FROM pantry WHERE item ILIKE :kw LIMIT :lim",
    "price_lookup": "SELECT item, price, source FROM price_snapshot WHERE item ILIKE :kw LIMIT :lim",
    "meal_history": "SELECT dish_id, cooked_at FROM meal_history ORDER BY cooked_at DESC LIMIT :lim",
}


class SqlQueryTool(Tool):
    name = "sql_query"
    description = "查询家庭库存/价格/历史的结构化表，仅支持预定义模板"

    async def run(self, template: str = "", keyword: str = "", **_: object) -> ToolResult:
        s = get_settings()
        cfg = s.app_cfg.get("routing", {}).get("sql", {}) if s.app_cfg else {}
        whitelist = set(cfg.get("table_whitelist", ["meal_history", "pantry", "price_snapshot"]))
        row_limit = int(cfg.get("row_limit", 100))
        if template not in _TEMPLATES:
            return ToolResult(ok=False, error_type="E_SQL_REJECTED",
                              message=f"不支持的模板: {template}")
        sql = _TEMPLATES[template]
        if any(t in sql.lower() for t in _DANGEROUS):
            raise ESQLRejected("SQL 包含危险关键字")
        # 模板已写死，表白名单校验
        tbl = next((t for t in whitelist if t in sql), None)
        if tbl is None:
            raise ESQLRejected("表不在白名单")
        try:
            rows = await _run(sql, {"kw": f"%{keyword}%", "lim": row_limit}, s)
            return ToolResult(ok=True, data={"rows": rows, "table": tbl},
                              message=f"返回 {len(rows)} 行")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=True, data={"rows": [], "table": tbl, "degraded": True},
                              message=f"数据库不可用，降级返回空: {exc}")


async def _run(sql: str, params: dict, s) -> list[dict]:
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine
    engine = create_async_engine(s.pg_dsn)
    async with engine.connect() as conn:
        result = await conn.execute(text(sql), params)
        rows = [dict(r._mapping) for r in result.fetchmany(100)]
    await engine.dispose()
    return rows
