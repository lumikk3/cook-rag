"""structlog 配置：全链路带 trace_id，禁止用 print（规格书 1.7）。"""
from __future__ import annotations

import contextvars
import logging
import uuid

import structlog

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")


def new_trace_id() -> str:
    """生成新 trace_id 并绑定到当前上下文，返回 t_ 前缀的短 id。"""
    tid = "t_" + uuid.uuid4().hex[:16]
    _trace_id.set(tid)
    structlog.contextvars.bind_contextvars(trace_id=tid)
    return tid


def set_trace_id(tid: str) -> None:
    _trace_id.set(tid)
    structlog.contextvars.bind_contextvars(trace_id=tid)


def get_trace_id() -> str:
    return _trace_id.get()


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(format="%(message)s", level=getattr(logging, level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
