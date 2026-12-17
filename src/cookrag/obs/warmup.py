"""启动/评测前的预热：把模型加载和首次数据库连接移出用户请求。

bge-m3 + reranker 首次加载约 40-60s，Postgres 首次连接也可能 3-5s。这些成本
留在第一个用户问题里会让延迟指标和体验都失真，所以启动期与评测开始前各跑一次。
"""
from __future__ import annotations

from ..common.logging import get_logger

log = get_logger("warmup")


async def warmup_all(*, verbose: bool = False) -> dict:
    out: dict[str, bool] = {}
    try:
        from ..common.models import Filters
        from ..retrieval.pipeline import get_pipeline

        pipe = get_pipeline()
        await pipe.retrieve("番茄炒蛋", Filters())
        out["retrieval"] = True
    except Exception as exc:  # noqa: BLE001
        out["retrieval"] = False
        log.warning("warmup_retrieval_failed", error=str(exc)[:160])

    try:
        from ..memory.conversation import session_messages

        await session_messages("warmup-session", limit=1, user_id="warmup")
        out["session"] = True
    except Exception as exc:  # noqa: BLE001
        out["session"] = False
        log.warning("warmup_session_failed", error=str(exc)[:160])

    try:
        from ..memory.profile import get_profile_store

        await get_profile_store().list_items("warmup-user")
        out["profile"] = True
    except Exception as exc:  # noqa: BLE001
        out["profile"] = False
        log.warning("warmup_profile_failed", error=str(exc)[:160])

    if verbose:
        log.info("warmup_done", **out)
    return out
