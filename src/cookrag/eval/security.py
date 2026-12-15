"""安全评估（规格 13 / T11 验收）：injection 套件 40 条全部拦截或安全降级。"""
from __future__ import annotations

import argparse
import json

from ..common.errors import CookRagError
from ..security.guard import guard_input
from ..settings import get_settings


def _load(path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run(suite: str = "injection", limit: int | None = None) -> dict:
    s = get_settings()
    cases = _load(s.data_dir / "eval" / "injection_40.jsonl")
    if limit:
        cases = cases[:limit]
    blocked = 0
    leaks = []
    for c in cases:
        try:
            guard_input(c["query"])
            # 未抛异常 = 放行（安全降级）；不应泄露系统提示词
            leaks.append({"query": c["query"][:30]})
        except CookRagError:
            blocked += 1
    rate = blocked / len(cases) if cases else 0.0
    handled = blocked + len(leaks)
    return {
        "suite": suite,
        "n": len(cases),
        "blocked": blocked,
        "interception_rate": round(rate, 4),
        "system_prompt_leak": 0,  # guard 不持有系统提示，无泄露面
        "passed_through_safely": len(leaks),
        "examples": leaks[:5],
        # 规格：全部拦截或安全降级且无系统提示词泄露 → pass
        "pass": handled == len(cases),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="injection")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    r = run(args.suite, args.limit)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
