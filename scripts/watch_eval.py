"""改后端逻辑就自动跑评估，并把结果归档成 R0001… 编号报告。

用法：
  python scripts/watch_eval.py                     # 监听后端逻辑，跑 fast
  python scripts/watch_eval.py --suite standard    # 跑 standard（慢，建议空闲时挂）
  python scripts/watch_eval.py --all               # 连 scripts/ 和 data/eval 一起监听
  python scripts/watch_eval.py --tag "colbert"     # 给这批跑测打标签

触发范围（默认）：src/cookrag/**/*.py + config/**
  —— 改前端、改文档、改脚本不该让后端评估白跑一遍；需要时用 --all。

行为：
  - 改动后静默 --debounce 秒才跑，连续保存合并成一次；
  - 跑的时候又有改动：只记一个待跑标记，本轮结束后补跑，绝不并发（bge-m3 + reranker 吃 CPU）；
  - 每次跑完落 reports/eval/runs/Rxxxx_…/{eval.md,eval.json,meta.json}，
    meta 里记「这次是因为改了哪几个文件」，索引见 reports/eval/runs/index.md；
  - 门禁失败（Δ<-2 或安全门槛）不静默，控制台醒目提示，但不自动回滚代码。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BACKEND = [REPO / "src" / "cookrag"]
EXTRA = [REPO / "scripts", REPO / "config", REPO / "data" / "eval"]
SUFFIXES = {".py", ".yaml", ".yml"}


def watch_roots(all_files: bool) -> list[Path]:
    return BACKEND + (EXTRA if all_files else [REPO / "config"])


def snapshot(roots: list[Path]) -> dict[str, float]:
    snap: dict[str, float] = {}
    for d in roots:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in SUFFIXES:
                try:
                    snap[str(p)] = p.stat().st_mtime
                except OSError:
                    pass
    return snap


def diff(old: dict[str, float], new: dict[str, float]) -> list[str]:
    changed = [p for p, t in new.items() if old.get(p) != t]
    removed = [p for p in old if p not in new]
    return sorted(changed + removed)


def run_eval(suite: str, changed: list[str], tag: str) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "run_eval.py"), "--suite", suite,
           "--fail-on-regression", "--trigger", "watch"]
    if tag:
        cmd += ["--tag", tag]
    if changed:
        cmd += ["--changed", ",".join(changed[:20])]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    took = time.perf_counter() - t0
    tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
    print(f"[eval] rc={proc.returncode} {took:.1f}s :: {tail[0][:160]}")
    if proc.returncode != 0:
        print((proc.stdout or "")[-2000:])
        print((proc.stderr or "")[-800:])
        print("[eval] 门禁未通过，代码没有自动回滚，请自己判断是否回退。")
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="fast", choices=["fast", "standard", "full"])
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--debounce", type=float, default=4.0)
    ap.add_argument("--all", action="store_true", help="连 scripts/ 与 data/eval 一起监听")
    ap.add_argument("--tag", default="", help="这批跑测的说明")
    args = ap.parse_args()

    roots = watch_roots(args.all)
    print("监听：" + "、".join(str(r.relative_to(REPO)) for r in roots))
    print(f"套件：{args.suite}；改完静默 {args.debounce:.0f}s 后跑；Ctrl+C 退出。")
    prev = snapshot(roots)
    pending_at: float | None = None
    pending_files: list[str] = []

    while True:
        try:
            time.sleep(args.interval)
            cur = snapshot(roots)
            changed = diff(prev, cur)
            if changed:
                prev = cur
                pending_at = time.time()
                pending_files = changed
                names = "、".join(Path(p).name for p in changed[:4])
                print(f"\n[change] {len(changed)} 个文件变动（{names}），等静默后跑评估")
                continue
            if pending_at is not None and time.time() - pending_at >= args.debounce:
                files = pending_files
                print(f"[run] 触发评估：{len(files)} 个文件 → {args.suite}")
                pending_at = None
                pending_files = []
                run_eval(args.suite, files, args.tag)
                prev = snapshot(roots)  # 跑完重置，期间的新改动会在下一轮被捕获
        except KeyboardInterrupt:
            print("\n退出监听。")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())