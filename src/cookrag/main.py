"""FastAPI 装配（规格书 4.1）：只做 wiring，业务逻辑在各模块。"""
from __future__ import annotations

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .common.errors import CookRagError
from .common.logging import configure_logging, get_logger, new_trace_id
from .common.models import Envelope, ErrorBody, ReadyzResponse
from .obs.health import run_readyz
from .settings import get_settings

log = get_logger("main")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(title="尝尝咸淡 RAG", version="0.1.0")

    @app.middleware("http")
    async def audit_middleware(request: Request, call_next):
        """审计中间件：只记「谁对哪个接口做了什么、结果如何」，不记正文。

        这里刻意放在 trace 中间件之前注册（Starlette 里先注册的是内层），
        这样进入这里时 trace_id 已经就绪，审计记录能和链路日志对上。
        """
        import time as _time

        from .obs.audit import action_of, get_audit_service, result_of
        from .security.auth import AuthError, decode_token

        start = _time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        if not path.startswith("/v1") or path.endswith(("/vision/image", "/library/image")):
            return response
        if path.startswith("/v1/vision/image") or path.startswith("/v1/library/image"):
            return response
        # 探活/元信息每 30s 一次，记进来只会把审计刷成流水账
        if path.startswith(("/v1/admin/readyz", "/v1/admin/info", "/v1/admin/healthz")):
            return response
        try:
            uid = "anon"
            raw = request.headers.get("authorization", "")
            if raw.lower().startswith("bearer "):
                try:
                    uid = decode_token(raw[7:].strip()).get("sub") or "anon"
                except AuthError:
                    uid = "anon"
            from .common.logging import get_trace_id as _tid
            await get_audit_service().record(
                uid=uid,
                action=action_of(request.method, path),
                target=f"{request.method} {path}"[:200],
                result=result_of(response.status_code),
                status_code=response.status_code,
                latency_ms=int((_time.perf_counter() - start) * 1000),
                ip=request.client.host if request.client else "",
                ua=request.headers.get("user-agent", ""),
                trace_id=_tid(),
                detail={"query": str(request.url.query)[:200]} if request.url.query else {},
            )
        except Exception:  # 审计不该把正常请求打挂
            pass
        return response

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next):
        tid = request.headers.get("x-trace-id") or new_trace_id()
        from .common.logging import set_trace_id
        set_trace_id(tid)
        response = await call_next(request)
        response.headers["x-trace-id"] = tid
        return response

    @app.exception_handler(CookRagError)
    async def cookrag_error_handler(request: Request, exc: CookRagError):
        from .common.logging import get_trace_id
        body = Envelope(ok=False, error=ErrorBody(**exc.to_dict()), trace_id=get_trace_id())
        return JSONResponse(status_code=exc.http_status, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        from .common.errors import EInternal
        from .common.logging import get_trace_id
        log.exception("unhandled", error=str(exc))
        err = EInternal(message=str(exc))
        body = Envelope(ok=False, error=ErrorBody(**err.to_dict()), trace_id=get_trace_id())
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.on_event("startup")
    async def _warmup_models() -> None:
        """预热嵌入/重排模型：bge-m3 首次加载约 40-50s，放到启动期做，
        否则第一条检索会把这段时间算进工具超时（表现为随机的 E_UPSTREAM）。"""
        import asyncio

        try:
            from .retrieval.pipeline import get_pipeline
            await asyncio.to_thread(get_pipeline)
            log.info("retrieval_pipeline_warmed")
        except Exception as exc:  # noqa: BLE001
            log.warning("retrieval_warmup_failed", error=str(exc)[:160])

        # 上传图 24h TTL：启动扫一遍，之后每小时扫（方案 6.8）
        try:
            from .vision.storage import cleanup

            await asyncio.to_thread(cleanup)
            interval = float(settings.vision_cfg.get("vision", {}).get("cleanup_interval_s", 3600))

            async def _loop() -> None:
                while True:
                    await asyncio.sleep(interval)
                    try:
                        await asyncio.to_thread(cleanup)
                    except Exception:  # noqa: BLE001
                        continue

            asyncio.create_task(_loop())
        except Exception as exc:  # noqa: BLE001
            log.warning("upload_cleanup_failed", error=str(exc)[:120])

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    @app.get("/readyz")
    async def readyz() -> ReadyzResponse:
        checks = await run_readyz(settings)
        ok = all(c.ok for c in checks.values())
        return ReadyzResponse(ok=ok, checks=checks)

    # 延迟导入路由，避免循环依赖；T5/T8 起逐步挂载
    try:
        from .api.routes_admin import router as admin_router
        from .api.routes_audit import router as audit_router
        from .api.routes_auth import router as auth_router
        from .api.routes_chat import router as chat_router
        from .api.routes_library import router as library_router
        from .api.routes_profile import router as profile_router
        from .api.routes_sessions import router as sessions_router
        from .api.routes_spin import router as spin_router
        from .api.routes_vision import router as vision_router
        app.include_router(auth_router, prefix="/v1")
        app.include_router(sessions_router, prefix="/v1")
        app.include_router(chat_router, prefix="/v1")
        app.include_router(admin_router, prefix="/v1")
        app.include_router(profile_router, prefix="/v1")
        app.include_router(library_router, prefix="/v1")
        app.include_router(vision_router, prefix="/v1")
        app.include_router(spin_router, prefix="/v1")
        app.include_router(audit_router, prefix="/v1")
    except ImportError:
        pass  # T0 阶段路由尚未实现

    # 前端静态站点（web/dist，同源托管，免 CORS）：构建产物存在才挂载
    from pathlib import Path

    from fastapi.responses import FileResponse, RedirectResponse, Response
    from fastapi.staticfiles import StaticFiles

    dist = Path(__file__).resolve().parents[2] / "web" / "dist"

    class _SPAStaticFiles(StaticFiles):
        """Windows 下非法文件名（如 `/app/**`）会抛 OSError；兜底为 SPA 首页而非 500。"""

        async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
            try:
                return await super().get_response(path, scope)
            except (OSError, ValueError):
                if path.startswith("assets/"):
                    return Response("Not Found", status_code=404)
                return FileResponse(dist / "index.html")

    if (dist / "index.html").is_file():
        app.mount("/app", _SPAStaticFiles(directory=str(dist), html=True), name="web")

        @app.get("/", include_in_schema=False)
        async def _root() -> RedirectResponse:
            return RedirectResponse(url="/app/")

    return app


app = create_app()


def main() -> None:
    settings = get_settings()
    uvicorn.run("cookrag.main:app", host="0.0.0.0", port=8000, reload=settings.env == "dev")


if __name__ == "__main__":
    main()
