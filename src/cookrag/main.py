"""FastAPI 装配（规格书 4.1）：只做 wiring，业务逻辑在各模块。"""
from __future__ import annotations

import asyncio
from importlib import import_module

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .common.errors import CookRagError
from .common.logging import configure_logging, get_logger, new_trace_id
from .common.models import Envelope, ErrorBody, ReadyzResponse
from .obs.health import run_readyz
from .settings import get_settings

log = get_logger("main")

# 后台任务的强引用：create_task 的返回值不保存会被 GC 掉，任务凭空消失还查不出原因
_bg_tasks: set[asyncio.Task] = set()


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
        # 规格 14.3：429 必须带 Retry-After，客户端才能知道多久后可重试
        headers = {"Retry-After": "60"} if exc.code == "E_RATE_LIMIT" else None
        return JSONResponse(status_code=exc.http_status, content=body.model_dump(),
                            headers=headers)

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        from .common.errors import EInternal
        from .common.logging import get_trace_id
        # 错误脱敏：异常原文只进日志（log.exception 记全量）。
        # DECISION: 响应里的 message 走 EInternal.user_message 通用文案——
        # to_dict() 取的是 user_message 而不是 message，所以 str(exc) 只留在
        # 异常对象与日志里，不会回给客户端；这里不改成透传。
        log.exception("unhandled", error=str(exc))
        err = EInternal(message=str(exc))
        body = Envelope(ok=False, error=ErrorBody(**err.to_dict()), trace_id=get_trace_id())
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.on_event("startup")
    async def _warmup_models() -> None:
        """预热嵌入/重排模型：bge-m3 首次加载约 40-50s，放到启动期做，
        否则第一条检索会把这段时间算进工具超时（表现为随机的 E_UPSTREAM）。"""

        try:
            from .obs.warmup import warmup_all
            state = await warmup_all()
            log.info("retrieval_pipeline_warmed", **state)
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

            # DECISION: create_task 的结果必须留强引用，否则任务可能被 GC 提前回收
            task = asyncio.create_task(_loop())
            _bg_tasks.add(task)
            task.add_done_callback(_bg_tasks.discard)
        except Exception as exc:  # noqa: BLE001
            log.warning("upload_cleanup_failed", error=str(exc)[:120])

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    @app.get("/readyz")
    async def readyz() -> ReadyzResponse:
        checks = await run_readyz(settings)
        # 错误脱敏：探测异常原文（连接串/凭据可能混在里面）记全量日志，
        # 响应里只留异常类型名。obs/health.py 的产出格式由其负责人维护，这里兜底。
        for name, c in checks.items():
            if c.error:
                log.warning("readyz_check_failed", check=name, error=c.error)
                c.error = c.error.split(":", 1)[0].strip() or "unhealthy"
        ok = all(c.ok for c in checks.values())
        return ReadyzResponse(ok=ok, checks=checks)

    # 延迟导入路由，避免循环依赖；T5/T8 起逐步挂载。
    # DECISION: 逐模块 try/except——原先 9 个路由共用一个 except ImportError: pass，
    # 任何一个 import 失败会让全部路由静默消失（服务照常启动、接口 404）。
    # 现在单个失败只丢它自己并留 exception 日志；auth/chat 是核心路由，
    # 挂不上必须让启动失败，否则「能起来但没人能登录/对话」更难查。
    _ROUTE_MODULES = (
        ("auth", ".api.routes_auth"),
        ("sessions", ".api.routes_sessions"),
        ("chat", ".api.routes_chat"),
        ("admin", ".api.routes_admin"),
        ("profile", ".api.routes_profile"),
        ("library", ".api.routes_library"),
        ("vision", ".api.routes_vision"),
        ("spin", ".api.routes_spin"),
        ("audit", ".api.routes_audit"),
    )
    _CORE_ROUTES = frozenset({"auth", "chat"})
    for name, mod in _ROUTE_MODULES:
        try:
            router = import_module(mod, package=__package__).router
            app.include_router(router, prefix="/v1")
        except Exception:  # noqa: BLE001
            if name in _CORE_ROUTES:
                raise
            log.exception("route_mount_failed", router=name)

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

    # shutdown 钩子：检索管道（Milvus/ES 连接）与 LLM 客户端（httpx 连接池）
    # 必须显式关闭，否则每次重启进程都会留一堆半开连接。
    @app.on_event("shutdown")
    async def _release_resources() -> None:
        from .llm.client import close_llm
        from .retrieval.pipeline import close_pipeline

        for name, closer in (("pipeline", close_pipeline), ("llm", close_llm)):
            try:
                await closer()
            except Exception:  # noqa: BLE001
                log.exception("shutdown_close_failed", resource=name)

    return app


app = create_app()


def main() -> None:
    settings = get_settings()
    uvicorn.run("cookrag.main:app", host="0.0.0.0", port=8000, reload=settings.env == "dev")


if __name__ == "__main__":
    main()
