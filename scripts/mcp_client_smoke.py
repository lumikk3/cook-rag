"""MCP 客户端冒烟：按真实 MCP 流程调用本项目的 stdio server。

验证：initialize → notifications/initialized → tools/list → tools/call。
用法：python scripts/mcp_client_smoke.py
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "cookrag.mcp_server"],
        cwd=str(REPO), env=env, text=True, encoding="utf-8",
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        bufsize=1,
    )
    inbox: queue.Queue = queue.Queue()
    errors: list[str] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            inbox.put(line)
        inbox.put(None)

    def err_reader() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            errors.append(line.rstrip())

    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=err_reader, daemon=True).start()

    def send(payload: dict) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def recv(rid: int, timeout_s: float = 180.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                line = inbox.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == rid:
                return msg
        raise TimeoutError(f"等待 id={rid} 超时；stderr={errors[-5:]}")

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "cook-rag-smoke", "version": "0.1"}}})
        init = recv(1, 30)
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listing = recv(2, 30)
        names = [t["name"] for t in listing["result"]["tools"]]
        assert "search_recipes" in names, names

        send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "search_recipes",
                         "arguments": {"query": "红烧肉", "top_k": 2,
                                       "filters": {"tenant_id": "default"}}}})
        call = recv(3, 180)
        assert call["result"]["isError"] is False, call
        payload = json.loads(call["result"]["content"][0]["text"])
        rows = payload.get("data") or []
        assert rows, payload

        print(json.dumps({
            "initialize": init["result"].get("protocolVersion"),
            "tools": names,
            "search_recipes_ok": True,
            "returned": [r.get("name") for r in rows][:2],
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
