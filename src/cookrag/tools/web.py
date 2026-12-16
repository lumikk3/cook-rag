"""联网检索（P0 降级链最后一环）：知识库不足时兜底，结果必须标注「来自网络、未核实」。

支持 tavily / bocha / serper / duckduckgo 四种后端，由 WEB_SEARCH_PROVIDER 切换。
未配置时返回 ok=False（不抛异常），让编排器给出「抱歉查不到」而不是 500。
"""
from __future__ import annotations

import hashlib
import json
import time

import httpx

from ..common.logging import get_logger
from ..common.models import Citation, ToolResult
from ..security.guard import redact_pii
from ..settings import get_settings
from .registry import Tool

log = get_logger("tools.web")

# 脱敏占位符：query 里出现这些，说明敏感信息已经被替换掉
_PII_TAGS = ("[手机号]", "[邮箱]", "[身份证]")


async def _tavily(q: str, key: str, n: int, timeout: float) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.post("https://api.tavily.com/search", json={
            "api_key": key, "query": q, "max_results": n,
            "search_depth": "basic", "include_answer": False,
        })
        r.raise_for_status()
        raw = r.json().get("results", [])
    return [{"title": x.get("title", ""), "url": x.get("url", ""),
             "snippet": (x.get("content") or "")[:400]} for x in raw]


async def _bocha(q: str, key: str, n: int, timeout: float) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.post("https://api.bochaai.com/v1/web-search",
                         headers={"Authorization": f"Bearer {key}"},
                         json={"query": q, "summary": True, "count": n})
        r.raise_for_status()
        pages = (r.json().get("data") or {}).get("webPages", {}).get("value", [])
    return [{"title": x.get("name", ""), "url": x.get("url", ""),
             "snippet": (x.get("summary") or x.get("snippet") or "")[:400]} for x in pages]


async def _serper(q: str, key: str, n: int, timeout: float) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.post("https://google.serper.dev/search",
                         headers={"X-API-KEY": key, "Content-Type": "application/json"},
                         json={"q": q, "num": n})
        r.raise_for_status()
        raw = r.json().get("organic", [])
    return [{"title": x.get("title", ""), "url": x.get("link", ""),
             "snippet": (x.get("snippet") or "")[:400]} for x in raw]


async def _ddg(q: str, _key: str, n: int, timeout: float) -> list[dict]:
    """零 key 兜底：只有摘要和相关条目，质量一般，仅在没配 key 时用。"""
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.get("https://api.duckduckgo.com/",
                        params={"q": q, "format": "json", "no_html": 1, "skip_disambig": 1})
        r.raise_for_status()
        d = r.json()
    out: list[dict] = []
    if d.get("AbstractText"):
        out.append({"title": d.get("Heading") or q, "url": d.get("AbstractURL", ""),
                    "snippet": d["AbstractText"][:400]})
    for t in (d.get("RelatedTopics") or []):
        if isinstance(t, dict) and t.get("Text"):
            out.append({"title": (t.get("Text") or "")[:40], "url": t.get("FirstURL", ""),
                        "snippet": (t.get("Text") or "")[:400]})
        if len(out) >= n:
            break
    return out[:n]


_PROVIDERS = {"tavily": _tavily, "bocha": _bocha, "serper": _serper, "duckduckgo": _ddg}


class WebSearchTool(Tool):
    name = "web_search"
    description = "联网搜索（仅当本地菜谱缺信息时使用，未配置则降级）。"

    async def run(self, query: str) -> ToolResult:
        s = get_settings()
        t0 = time.perf_counter()
        provider = (s.web_search_provider or "none").lower()
        # 结果条数优先读 routing.yaml 的 web.max_results（显式配置），否则用 env 字段
        max_results = int((s.routing_cfg.get("web") or {}).get("max_results")
                          or s.web_search_max_results)

        # 出网前脱敏（规格 14.4）：手机号/邮箱/身份证一律不外发，
        # 本地检索可以用原句，但发给第三方搜索服务的只能是脱敏后的 query。
        # 这里再做一次兜底，防止绕过 routes_chat 的调用方（MCP / 脚本 / 评测）漏脱敏。
        safe_query = redact_pii(query)
        # 可能是这里刚脱敏，也可能是上游 routes_chat 已脱敏过、占位符还在，
        # 两种都算「出网 query 不含原始敏感信息」。
        redacted = safe_query != query or any(t in safe_query for t in _PII_TAGS)
        base_trace = {"provider": provider, "query": safe_query[:60], "redacted": redacted}

        if not s.web_search_enabled or provider not in _PROVIDERS:
            return ToolResult(ok=False, error_type="E_WEB_UNAVAILABLE",
                              message="未配置联网检索", suggest="请在 .env 配置 WEB_SEARCH_PROVIDER / WEB_SEARCH_API_KEY",
                              trace={**base_trace, "configured": False})
        if provider != "duckduckgo" and not s.web_search_api_key:
            return ToolResult(ok=False, error_type="E_WEB_UNAVAILABLE",
                              message="缺少搜索 API key", suggest="在 .env 填 WEB_SEARCH_API_KEY",
                              trace={**base_trace, "configured": False})

        cached = await _cache_get(safe_query)
        if cached:
            return self._pack(safe_query, cached, provider, int((time.perf_counter() - t0) * 1000),
                              cached=True, degraded=False, redacted=redacted, adopted=True)

        # 每日配额：一轮对话最多联网 1 次，这里再兜一层「今天总共花了多少次」
        quota_ok, used = await _quota_take()
        if not quota_ok:
            log.warning("web_search_quota_exceeded", used=used, limit=s.web_search_daily_quota)
            return ToolResult(ok=False, error_type="E_WEB_QUOTA",
                              message=f"今日联网检索已达上限（{s.web_search_daily_quota} 次）",
                              trace={**base_trace, "used_today": used, "quota": s.web_search_daily_quota,
                                     "took_ms": int((time.perf_counter() - t0) * 1000)})

        try:
            results = await _PROVIDERS[provider](safe_query, s.web_search_api_key,
                                                 max_results, s.web_search_timeout_s)
        except Exception as exc:  # noqa: BLE001
            log.warning("web_search_failed", provider=provider, error=str(exc))
            return ToolResult(ok=False, error_type="E_WEB_UNAVAILABLE",
                              message=f"联网检索失败：{type(exc).__name__}",
                              retryable=True, trace={**base_trace, "error": str(exc)[:120],
                                                     "took_ms": int((time.perf_counter() - t0) * 1000)})

        results = [r for r in results if r.get("url") or r.get("snippet")][:max_results]
        await _cache_set(safe_query, results)
        return self._pack(safe_query, results, provider, int((time.perf_counter() - t0) * 1000),
                          redacted=redacted, adopted=bool(results))

    def _pack(self, query: str, results: list[dict], provider: str, took_ms: int,
              *, cached: bool = False, degraded: bool = False,
              redacted: bool = False, adopted: bool = False) -> ToolResult:
        citations = [
            Citation(dish_id=r.get("url") or f"web:{i}", display_name=r.get("title") or r.get("url", ""),
                     source_path=_host(r.get("url", "")), source="web", url=r.get("url"))
            for i, r in enumerate(results, 1) if r.get("title") or r.get("url")
        ]
        return ToolResult(ok=bool(results), data=results, citations=citations,
                          message="" if results else "联网检索没有可用结果",
                          trace={"provider": provider, "count": len(results), "took_ms": took_ms,
                                 "cached": cached, "degraded": degraded, "query": query[:60],
                                 "redacted": redacted, "adopted": adopted})


def _host(url: str) -> str:
    try:
        return url.split("//", 1)[-1].split("/", 1)[0]
    except Exception:  # noqa: BLE001
        return url


async def _redis():
    from redis.asyncio import Redis
    return Redis.from_url(get_settings().redis_url)


async def _cache_get(query: str) -> list[dict] | None:
    try:
        r = await _redis()
        try:
            raw = await r.get(f"websearch:{hashlib.sha1(query.encode()).hexdigest()}")
        finally:
            await r.aclose()
        return json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001
        return None


async def _cache_set(query: str, results: list[dict]) -> None:
    try:
        r = await _redis()
        try:
            await r.set(f"websearch:{hashlib.sha1(query.encode()).hexdigest()}",
                        json.dumps(results, ensure_ascii=False),
                        ex=get_settings().web_search_cache_ttl_s)
        finally:
            await r.aclose()
    except Exception:  # noqa: BLE001
        return


async def _quota_take() -> tuple[bool, int]:
    """每日联网配额（Redis 计数，跨进程/重启共享）；Redis 不可用时放行，不阻断问答。"""
    s = get_settings()
    limit = s.web_search_daily_quota
    if limit <= 0:
        return True, 0
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(s.redis_url)
        try:
            key = f"webq:{time.strftime('%Y%m%d')}"
            used = int(await r.incr(key))
            if used == 1:
                await r.expire(key, 172800)
            return used <= limit, used
        finally:
            await r.aclose()
    except Exception:  # noqa: BLE001
        return True, 0


async def answer_with_web(system: str, user: str, **kwargs) -> str:
    """给答案生成用的轻封装，便于测试时替换（temperature/fast 等参数原样透传）。"""
    from ..llm.client import get_llm
    return await get_llm().generate(system, user, **kwargs)
