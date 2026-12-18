"""评估跑测底座：把一个 case 喂给真实编排器，收集所有事件供指标计算。

DECISION: 进程内直接跑 `Orchestrator.run()`，不走 HTTP：省掉序列化与网络抖动，
延迟指标更接近模型本身的耗时；同时能拿到全量 trace span 做归因。
"""
from __future__ import annotations

import json
import time

from ..common.logging import get_logger
from ..orchestrator.orchestrator import Orchestrator

log = get_logger("eval.harness")


async def run_case(query: str, *, session_id: str | None = None,
                   user_id: str = "eval", emit_trace: bool = True,
                   mode: str | None = None) -> dict:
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
    try:
        async for ev in orch.run(query, session_id, emit_trace=emit_trace, user_id=user_id,
                                 mode=mode):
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
    except Exception as exc:  # noqa: BLE001
        # 单条 case 的意外异常不能带走整批评测；记 error，让指标把它算失败样本
        log.warning("eval_case_crashed", error=f"{type(exc).__name__}: {exc}"[:160])
        rec["error"] = {"code": "E_EVAL_CASE", "message": str(exc)[:200],
                        "retryable": False}
    rec["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return rec


async def run_turn(query: str, *, session_id: str, user_id: str = "eval",
                   emit_trace: bool = True, mode: str | None = None) -> dict:
    """多轮评测用：按 HTTP 入口的语义写会话历史，再跑一轮。

    此前 run_case 只读不写 history——进程内评测里每一轮都是孤立单轮，
    多轮指代/话题延续根本没被真正测过（线上则由 routes_chat 负责写）。
    """
    from ..memory.store import get_session_store

    store = get_session_store()
    await store.append(session_id, "user", query, uid=user_id)
    rec = await run_case(query, session_id=session_id, user_id=user_id,
                         emit_trace=emit_trace, mode=mode)
    answer = (rec.get("answer") or "").strip()
    if answer and not rec.get("error"):
        await store.append(session_id, "assistant", answer, uid=user_id)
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
