"""健康探测（规格书 5.3）：/readyz 逐项列出依赖状态与延迟，不能只返回 ok。"""
from __future__ import annotations

import asyncio
import time

from ..common.logging import get_logger
from ..common.models import ReadyCheck
from ..settings import Settings

log = get_logger("obs.health")

# DECISION: 探测异常常带主机名 / DSN / 连接串等内部信息，响应里只留通用文案，
# 完整堆栈走 structlog（log.exception），只进日志不进 HTTP 响应。
_PROBE_ERR = "探测失败"


async def _probe(name: str, coro, *, timeout: float = 3.0) -> ReadyCheck:
    """运行探测协程，记录延迟；任何异常都转为不健康，不抛出。"""
    t0 = time.perf_counter()
    try:
        await asyncio.wait_for(coro, timeout=timeout)
        ms = int((time.perf_counter() - t0) * 1000)
        return ReadyCheck(ok=True, latency_ms=ms)
    except Exception as exc:  # noqa: BLE001
        ms = int((time.perf_counter() - t0) * 1000)
        log.exception("readyz_probe_failed", probe=name, error_type=type(exc).__name__)
        return ReadyCheck(ok=False, latency_ms=ms, error=_PROBE_ERR)


async def _redis(s: Settings) -> ReadyCheck:
    from redis.asyncio import Redis  # local import: 缺库时不崩导入
    r = Redis.from_url(s.redis_url)
    try:
        return await _probe("redis", r.ping())
    finally:
        await r.aclose()


async def _postgres(s: Settings) -> ReadyCheck:
    import asyncpg
    dsn = s.pg_dsn.replace("+asyncpg", "")
    conn = await asyncio.wait_for(asyncpg.connect(dsn), timeout=3)
    try:
        return await _probe("postgres", conn.fetchval("SELECT 1"))
    finally:
        await conn.close()


async def _milvus(s: Settings) -> ReadyCheck:
    from pymilvus import MilvusClient
    client = MilvusClient(uri=s.milvus_uri, timeout=3)
    try:
        return await _probe("milvus", asyncio.to_thread(client.list_collections))
    finally:
        client.close()


async def _elasticsearch(s: Settings) -> ReadyCheck:
    from elasticsearch import AsyncElasticsearch
    es = AsyncElasticsearch(s.es_url, request_timeout=3)
    try:
        return await _probe("elasticsearch", es.info())
    finally:
        await es.close()


async def _neo4j(s: Settings) -> ReadyCheck:
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
    try:
        return await _probe("neo4j", asyncio.to_thread(driver.verify_connectivity))
    finally:
        driver.close()


async def _llm(s: Settings) -> ReadyCheck:
    if s.offline_mode:
        return ReadyCheck(ok=True, mode="offline-recorded")
    if s.llm_api_key and s.llm_api_key != "sk-xxx":
        return ReadyCheck(ok=True, mode="configured")
    return ReadyCheck(ok=False, mode="unconfigured")


_PROBES = {
    "milvus": _milvus,
    "elasticsearch": _elasticsearch,
    "neo4j": _neo4j,
    "redis": _redis,
    "postgres": _postgres,
    "llm": _llm,
}


async def run_readyz(s: Settings) -> dict[str, ReadyCheck]:
    """并行跑全部依赖探测。"""
    names = list(_PROBES)
    results = await asyncio.gather(*[_PROBES[n](s) for n in names], return_exceptions=True)
    checks: dict[str, ReadyCheck] = {}
    for name, res in zip(names, results, strict=True):
        if isinstance(res, BaseException):
            # 探测协程在 gather 层炸掉（如依赖库没装），同样只回通用文案
            log.error("readyz_probe_crashed", probe=name, error_type=type(res).__name__,
                      exc_info=(type(res), res, res.__traceback__))
            checks[name] = ReadyCheck(ok=False, error=_PROBE_ERR)
        else:
            checks[name] = res
    return checks
