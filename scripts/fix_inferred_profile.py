"""修复历史推断条目（「猜猜是什么」存量脏数据）。默认 dry-run，只读。

三类问题一次处理：
1. 不是长期偏好的值（微波炉做菜、三菜一汤、清爽开胃、电饭煲简餐…）→ 删除；
2. hits/置信度被「再猜一次」刷高：按会话原话里**不同句子**的命中数重算；
3. evidence 被整批覆盖成同一句：按 value 在原话里重新找那句，找不到就清空。

只动 origin='inferred' 且 status='pending' 的条目；手填与已采信的一律不碰。

用法：
    python scripts/fix_inferred_profile.py            # 预览
    python scripts/fix_inferred_profile.py --uid u7   # 只预览某个账号
    python scripts/fix_inferred_profile.py --apply    # 真正写库
"""
from __future__ import annotations

import argparse
import asyncio
import re

import asyncpg

from cookrag.memory.candidate import clean_evidence, valid_candidate
from cookrag.security.accounts import get_session_archive
from cookrag.settings import get_settings

MAX_SESSIONS = 20
MAX_TEXTS = 400

# 只有带「偏好信号」的句子才算一次真实提及；单纯问「牛肉怎么做」不算。
_PREF_HINT = re.compile(
    r"(想吃|很想吃|好像吃|爱吃|喜欢吃|喜欢|不吃|不要|过敏|来点|多做|多放|少放|想做|"
    r"清淡|忌|受不了|讨厌|每次|以后|少油|减脂|低盐|控糖|素食)")


async def _user_texts(uid: str) -> list[str]:
    archive = get_session_archive()
    sessions = await archive.list(uid, limit=MAX_SESSIONS)
    texts: list[str] = []
    for s in sessions:
        snap = await archive.get(uid, s["id"])
        for m in (snap or {}).get("messages") or []:
            if m.get("role") != "user":
                continue
            text = str(m.get("text") or m.get("content") or "").strip()
            if text and not text.startswith("[图片]"):
                texts.append(clean_evidence(text))
        if len(texts) >= MAX_TEXTS:
            break
    return texts


def _plan(item: dict, texts: list[str]) -> dict:
    """返回 {action, hits, confidence, evidence, reason}；action ∈ keep|update|delete。"""
    value = item["value"]
    if not valid_candidate(item["kind"], value):
        return {"action": "delete", "reason": "不是长期偏好"}

    matched = [t for t in texts if value in t]
    prefer = [t for t in matched if _PREF_HINT.search(t)]
    hits = max(1, len(set(prefer)))
    confidence = round(min(0.85, 0.5 + 0.1 * hits), 2)
    current_ev = item.get("evidence") or ""
    # 现证据只要确实出现在原话里就保留；否则退到带偏好信号的那句；再找不到就清空
    if current_ev and current_ev in matched:
        evidence = current_ev
    elif prefer:
        evidence = clean_evidence(prefer[-1])[:160]
    else:
        evidence = ""
    current = {
        "hits": int(item.get("hits") or 1),
        "confidence": round(float(item.get("confidence") or 0.5), 2),
        "evidence": item.get("evidence") or "",
    }
    target = {"hits": hits, "confidence": confidence, "evidence": evidence}
    if current == target:
        return {"action": "keep", "reason": ""}
    changed = [k for k in target if current[k] != target[k]]
    return {"action": "update", "reason": "+".join(changed), **target}


async def _uids(conn: asyncpg.Connection, only: str | None) -> list[str]:
    if only:
        return [only]
    rows = await conn.fetch(
        "SELECT DISTINCT user_id FROM profile_item"
        " WHERE origin='inferred' ORDER BY user_id")
    return [r["user_id"] for r in rows]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uid", help="只处理这个账号")
    parser.add_argument("--apply", action="store_true", help="真正写库（默认只预览）")
    args = parser.parse_args()

    dsn = get_settings().pg_dsn.replace("+asyncpg", "")
    conn = await asyncpg.connect(dsn)
    total = {"delete": 0, "update": 0, "keep": 0}

    for uid in await _uids(conn, args.uid):
        texts = await _user_texts(uid)
        rows = await conn.fetch(
            "SELECT id, kind, value, confidence, hits, evidence FROM profile_item"
            " WHERE user_id=$1 AND origin='inferred' AND status='pending'"
            " ORDER BY id", uid)
        if not rows:
            continue
        print(f"\n== {uid}（原文 {len(texts)} 句，待处理 {len(rows)} 条）==")
        for row in rows:
            item = dict(row)
            plan = _plan(item, texts)
            total[plan["action"]] += 1
            if plan["action"] == "keep":
                continue
            print(f'  [{plan["action"]}] #{item["id"]} {item["value"]!r} '
                  f'({item["kind"]}, 现 hits={item["hits"]} conf={item["confidence"]:.2f} '
                  f'ev={item["evidence"][:24]!r}) ← {plan["reason"]}')
            if plan["action"] == "update":
                print(f'       → hits={plan["hits"]} conf={plan["confidence"]:.2f} '
                      f'ev={plan["evidence"][:24]!r}')
            if not args.apply:
                continue
            if plan["action"] == "delete":
                await conn.execute("DELETE FROM profile_item WHERE user_id=$1 AND id=$2",
                                   uid, item["id"])
            else:
                await conn.execute(
                    "UPDATE profile_item SET hits=$3, confidence=$4, evidence=$5"
                    " WHERE user_id=$1 AND id=$2",
                    uid, item["id"], plan["hits"], plan["confidence"], plan["evidence"])

    print(f"\n汇总：删除 {total['delete']}，更新 {total['update']}，保持 {total['keep']}"
          f"（{'已写库' if args.apply else 'dry-run，未改动'}）")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
