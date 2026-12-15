"""管理路由（规格书 T8）：健康/就绪别名与运行信息。"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from ..common.logging import get_trace_id
from ..common.models import Envelope
from ..llm.embed import DIM
from ..obs.health import run_readyz
from ..settings import get_settings
from ..tools.recipe import _load_recipes

router = APIRouter()


@router.get("/admin/info")
async def info():
    s = get_settings()
    model_name = Path(s.embed_model_path).name
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "version": "0.1.0",
        "offline_mode": s.offline_mode,
        "recipe_count": len(_load_recipes()),
        "embed": {"dim": DIM, "model": model_name},
    })


@router.get("/admin/readyz")
async def admin_readyz():
    s = get_settings()
    checks = await run_readyz(s)
    ok = all(c.ok for c in checks.values())
    return Envelope(ok=ok, trace_id=get_trace_id(),
                    data={"checks": {k: v.model_dump() for k, v in checks.items()}})
