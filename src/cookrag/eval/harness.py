"""评估跑测底座：把一个 case 喂给真实编排器，收集所有事件供指标计算。

DECISION: 进程内直接跑 `Orchestrator.run()`，不走 HTTP：省掉序列化与网络抖动，
延迟指标更接近模型本身的耗时；同时能拿到全量 trace span 做归因。
"""
from __future__ import annotations

import json
import time

from ..orchestrator.orchestrator import Orchestrator


async def run_case(query: str, *, session_id: str | None = None,
                   user_id: str = "eval", emit_trace: bool = True) -> dict:
    t0 = time.perf_counter()
    orch = Orchestrator()
    rec: dict = {
        "query": query,
        "answer": "",
        "citations": [],
        "source": "kb",
        "traces": [],
        "events": [],
        "clarify": None,
        "error": None,
        "elapsed_ms": 0,
        "intent": None,
    }
    async for ev in orch.run(query, session_id, emit_trace=emit_trace, user_id=user_id):
        kind = ev.get("event")
        data = ev.get("data") or {}
        rec["events"].append({"event": kind, "data": data,
                              "t_ms": int((time.perf_counter() - t0) * 1000)})
        if kind == "trace":
            rec["traces"].append(data)
        elif kind == "delta":
            rec["answer"] += data.get("text") or ""
        elif kind == "citation":
            rec["citations"] = data.get("citations") or []
            rec["source"] = data.get("source") or "kb"
        elif kind == "clarify":
            rec["clarify"] = data
        elif kind == "error":
            rec["error"] = data
        elif kind == "intent" and data.get("type"):
            rec["intent"] = data
    rec["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return rec


def span(rec: dict, name: str) -> dict | None:
    for t in rec.get("traces", []):
        if t.get("span") == name:
            return t
    return None


def spans(rec: dict, name: str) -> list[dict]:
    return [t for t in rec.get("traces", []) if t.get("span") == name]


def dump(records: list[dict], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
