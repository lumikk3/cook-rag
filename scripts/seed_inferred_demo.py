"""演示/自测用：给指定账号造两条「猜猜是什么」的待确认条目。

用法：python scripts/seed_inferred_demo.py u3
只在开发机上手动跑，不影响真实逻辑。
"""
import asyncio
import sys

import asyncpg

ROWS = [
    ("like", "辣", "辣", 0.72, "consolidate", "你两次提到「越辣越好」，还说要小米辣多放点", 2),
    ("dislike", "香菜", "香菜", 0.64, "consolidate", "你说过香菜别放，受不了那个味", 1),
    ("like", "番茄", "番茄", 0.58, "consolidate", "你常问番茄相关的家常菜", 1),
]


async def main(uid: str) -> None:
    conn = await asyncpg.connect("postgresql://cookrag:cookrag@localhost:5432/cookrag")
    for kind, value, norm, conf, source, ev, hits in ROWS:
        await conn.execute(
            "INSERT INTO profile_item (user_id, kind, value, norm, confidence, source, evidence,"
            " hits, origin, status) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'inferred','pending')"
            " ON CONFLICT (user_id, kind, norm) DO UPDATE SET origin='inferred',"
            " status='pending', source=EXCLUDED.source, confidence=EXCLUDED.confidence,"
            " evidence=EXCLUDED.evidence",
            uid, kind, value, norm, conf, source, ev, hits)
    n = await conn.fetchval(
        "SELECT count(*) FROM profile_item WHERE user_id=$1 AND origin='inferred'", uid)
    print("inferred rows for", uid, ":", n)
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "u3"))
