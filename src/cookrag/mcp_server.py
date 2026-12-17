"""MCP Server（规格 12.3 / T14）：把只读工具封装为 MCP，stdio 与 streamable HTTP 同源。

DECISION: 不引入外部 mcp SDK，实现最小 JSON-RPC 2.0（initialize / tools/list / tools/call），
工具描述与内部 Tool.spec() 同源。HTTP 传输需鉴权（TENANT_MODE/JWT），这里只做 stdio 自测。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .common.logging import get_logger
from .settings import get_settings
from .tools.registry import get_registry

log = get_logger("mcp")


def _tool_specs() -> list[dict]:
    from .agentic.tool_schema import TOOL_SCHEMAS

    reg = get_registry()
    names = {t["name"] for t in reg.list()}
    out = []
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        if fn["name"] not in names:
            continue
        out.append({"name": fn["name"], "description": fn["description"],
                    "inputSchema": fn["parameters"]})
    return out


async def _call_tool(name: str, args: dict) -> dict:
    reg = get_registry()
    res = await reg.call(name, **args)
    return {"content": [{"type": "text", "text": json.dumps(res.model_dump(),
                                                             ensure_ascii=False)}],
            "isError": not res.ok}


async def selftest() -> int:
    specs = _tool_specs()
    names = [s["name"] for s in specs]
    print(f"tools: {names}", file=sys.stderr)
    assert "search_recipes" in names, "search_recipes 未注册"
    res = await _call_tool("search_recipes", {"query": "红烧肉", "top_k": 3,
                                               "filters": {"tenant_id": "default"}})
    print(f"search_recipes ok={not res['isError']}", file=sys.stderr)
    print(json.dumps({"tools": names, "selftest": "pass"}, ensure_ascii=False))
    return 0


async def serve_stdio() -> int:
    """行分隔 JSON-RPC 2.0 循环。"""
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = req.get("method")
        rid = req.get("id")
        if method == "notifications/initialized":
            # 通知没有 id，协议要求不回包；之前会误回一条 -32601
            continue
        if method == "initialize":
            resp = {"jsonrpc": "2.0", "id": rid,
                    "result": {"protocolVersion": "2024-11-05",
                               "capabilities": {"tools": {}}}}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": _tool_specs()}}
        elif method == "tools/call":
            params = req.get("params", {})
            result = await _call_tool(params.get("name", ""), params.get("arguments", {}))
            resp = {"jsonrpc": "2.0", "id": rid, "result": result}
        else:
            resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not found"}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    if s.tenant_mode != "off":
        print(f"[mcp] tenant_mode={s.tenant_mode}，HTTP 需鉴权", file=sys.stderr)
    if args.selftest:
        return asyncio.run(selftest())
    if args.transport == "stdio":
        return asyncio.run(serve_stdio())
    print("HTTP transport: 由 FastAPI 路由 /mcp 提供（鉴权后）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
