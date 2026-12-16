"""按当前口径重算历史归档报告（口径改了、但不想重跑整轮时用）。

原始 metrics 都留在 `eval.json` 里，所以重算是「重新打分」，不是伪造数据：
分数、门禁、权重全部由 `cookrag.eval.report.build()` 现算，只覆盖由报告口径
决定的部分，`metrics` 与 `run_id` 保持原样。

用法：
    python scripts/recalc_eval.py                # 重算全部 run
    python scripts/recalc_eval.py R0016          # 只重算指定编号
    python scripts/recalc_eval.py --dry-run      # 只打印新旧分数，不落盘
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval import report as R  # noqa: E402
from cookrag.eval.archive import Archiver  # noqa: E402


def _runs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("R"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="*", help="只重算这些编号（默认全部）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = REPO / "reports" / "eval" / "runs"
    archiver = Archiver(REPO / "reports" / "eval", repo=REPO)
    picks = [p for p in _runs(root)
             if not args.run_ids or any(p.name.startswith(r) for r in args.run_ids)]
    if not picks:
        print("[WARN] 没找到匹配的 run")
        return 1

    for d in picks:
        ej = d / "eval.json"
        mj = d / "meta.json"
        if not ej.is_file():
            continue
        old = json.loads(ej.read_text(encoding="utf-8"))
        metrics = old.get("metrics") or {}
        suite = (json.loads(mj.read_text(encoding="utf-8")).get("suite")
                 if mj.is_file() else None) or old.get("suite") or "standard"

        new = R.build(suite, metrics)
        # 基线与 delta 属于「当次运行的历史事实」，重算不能凭空造，保持原值
        new["baseline_score"] = old.get("baseline_score")
        new["delta"] = old.get("delta")
        new["run_id"] = old.get("run_id")

        old_s = (old.get("composite") or {}).get("score")
        new_s = (new.get("composite") or {}).get("score")
        print(f"{d.name}: {old_s} -> {new_s} | 门禁 {old.get('gate')} -> "
              f"{'degraded' if new['env'].get('reliable') is False else ('failed' if any(not v for v in (new.get('quality_gates') or {}).values()) else 'passed')}")
        if args.dry_run:
            continue

        ej.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / "eval.md").write_text(R.render_markdown(new), encoding="utf-8")
        if mj.is_file():
            meta = json.loads(mj.read_text(encoding="utf-8"))
            quality = new.get("quality_gates") or {}
            env = new.get("env") or {}
            if (new.get("composite") or {}).get("blocked"):
                gate = "blocked"
            elif env.get("reliable") is False:
                gate = "degraded"
            elif any(not v for v in quality.values()):
                gate = "failed"
            elif isinstance(meta.get("delta"), (int, float)) and meta["delta"] < -2.0:
                gate = "failed"
            else:
                gate = "passed"
            meta.update({"composite": new_s, "scores": new.get("scores"),
                         "gate": gate, "env_reliable": env.get("reliable"),
                         "env_reason": env.get("reason") or "",
                         "quality_gates": quality, "env": env})
            mj.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.dry_run:
        archiver.rebuild_index()
        print("[OK] 索引已重建")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
