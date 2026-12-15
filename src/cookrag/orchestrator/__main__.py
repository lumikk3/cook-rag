"""编排器重放 CLI（规格 12.1 / T7 验收）：用夹具 trace 校验事件序列可复现。"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from ..settings import get_settings
from .orchestrator import run_chat


async def _run_query(query: str) -> list[str]:
    events: list[str] = []
    async for ev in run_chat(query):
        events.append(ev.get("event", "?"))
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    args = ap.parse_args()
    path = Path(args.replay)
    if not path.is_absolute():
        path = get_settings().data_dir / "fixtures" / path.name
    fixture = json.loads(path.read_text(encoding="utf-8"))
    actual = asyncio.run(_run_query(fixture["query"]))
    expected = fixture["expected_events"]
    ok = actual == expected
    print("expected:", expected)
    print("actual:  ", actual)
    print("replay_match:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
