"""一次对话的端到端探针：看 trace 里的通道计数、以及「为什么先推荐它」能不能答上。

用法：python scripts/probe_chat.py "问句1" "追问2" ...
不传参数时跑固定两条：复杂问句（应带 colbert）+ 追问解释（应走快照）。
"""
from __future__ import annotations

import json
import sys
import urllib.request
import uuid

URL = "http://localhost:8000/v1/chat"


def chat(msg: str, sid: str) -> dict:
    body = json.dumps({"message": msg, "session_id": sid, "stream": True},
                      ensure_ascii=False).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    text = ""
    hints: list[dict] = []
    spans: list[dict] = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload in ("", "[DONE]"):
                continue
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "delta":
                text += (ev.get("data") or {}).get("text") or ""
            elif ev.get("event") == "hint":
                hints.append(ev.get("data") or {})
            elif ev.get("event") == "trace":
                d = ev.get("data") or {}
                spans.append(d)
    return {"text": text, "spans": spans, "hints": hints}


def main() -> int:
    qs = sys.argv[1:] or [
        "黄焖鸡怎么做才不腥，焯水那一步和直接下锅比有什么区别，还有别的去腥办法吗",
        "为什么首要推荐它，凭什么排第一",
    ]
    sid = f"probe-{uuid.uuid4().hex[:8]}"
    for q in qs:
        r = chat(q, sid)
        print(f"\n===== 问：{q}")
        print(r["text"][:700])
        for h in r["hints"]:
            print(f"  [hint] {h}")
        for d in r["spans"]:
            if d.get("span") in ("route", "route_detail", "retrieve", "snapshot", "explain",
                                 "intent_ft", "judge", "answer", "clarify"):
                print(f"  [{d.get('span')}] " +
                      json.dumps({k: v for k, v in d.items() if k != 'span'},
                                 ensure_ascii=False)[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
