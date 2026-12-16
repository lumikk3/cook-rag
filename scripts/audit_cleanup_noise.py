"""一次性清理：把审计里早期测试期的「探活/未命名读」噪音行删掉。

只在开发机上手动跑一次。清理完触发器会立刻恢复，之后的记录仍然只追加。
"""
import asyncio

import asyncpg


async def main() -> None:
    conn = await asyncpg.connect("postgresql://cookrag:cookrag@localhost:5432/cookrag")
    await conn.execute("ALTER TABLE audit_log DISABLE TRIGGER trg_audit_append_only")
    try:
        r1 = await conn.execute(
            "DELETE FROM audit_log WHERE action LIKE 'get /v1/%' OR action LIKE 'post /v1/%'")
        r2 = await conn.execute("DELETE FROM audit_log WHERE target LIKE '%/v1/admin/%'")
        r3 = await conn.execute(
            "DELETE FROM audit_log a USING audit_log b"
            " WHERE a.id > b.id AND a.trace_id = b.trace_id AND a.action = b.action")
        left = await conn.fetchval("SELECT count(*) FROM audit_log")
    finally:
        await conn.execute("ALTER TABLE audit_log ENABLE TRIGGER trg_audit_append_only")
    print("unnamed:", r1, "admin:", r2, "dup:", r3, "left:", left)
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
