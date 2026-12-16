"""管理路由（规格书 T8）：健康/就绪别名与运行信息。"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends

from ..common.logging import get_trace_id
from ..common.models import Envelope
from ..llm.embed import DIM
from ..obs.health import run_readyz
from ..settings import get_settings
from ..tools.recipe import _load_recipes
from .deps import current_user

router = APIRouter()

# DECISION: 系统里没有角色（role）概念，这里至少要求登录；就绪探测的内部细节
# （主机名/DSN 等）由 obs/health.py 统一脱敏后才进响应。


@router.get("/admin/info")
async def info(user: dict = Depends(current_user)):
    s = get_settings()
    model_name = Path(s.embed_model_path).name
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "version": "0.1.0",
        "offline_mode": s.offline_mode,
        "recipe_count": len(_load_recipes()),
        "embed": {"dim": DIM, "model": model_name},
    })


@router.get("/admin/readyz")
async def admin_readyz(user: dict = Depends(current_user)):
    s = get_settings()
    checks = await run_readyz(s)
    ok = all(c.ok for c in checks.values())
    return Envelope(ok=ok, trace_id=get_trace_id(),
                    data={"checks": {k: v.model_dump() for k, v in checks.items()}})
