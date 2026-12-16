"""从某次归档的 metrics 生成「部分基线」：环境不可信时也不空等上游。

用法：
    python scripts/build_partial_baseline.py R0016 standard
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval import report as R  # noqa: E402


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    run_id, suite = sys.argv[1], sys.argv[2]
    root = REPO / "reports" / "eval" / "runs"
    d = next((p for p in root.iterdir() if p.is_dir() and p.name.startswith(run_id)), None)
    if d is None:
        print(f"[ERR] 找不到 {run_id}")
        return 1
    rep = R.build(suite, json.loads((d / "eval.json").read_text(encoding="utf-8"))["metrics"])
    bp = REPO / "reports" / "baseline.json"
    data = json.loads(bp.read_text(encoding="utf-8")) if bp.is_file() else {"suites": {}}
    suites = data.setdefault("suites", {})
    suites[suite] = {
        "schema": R.SCHEMA_VERSION, "suite": suite, "partial": True,
        "generated_at": rep["generated_at"], "scores": rep.get("scores"),
        "metric_values": rep.get("metrics"),
        "source_run": d.name,
        "note": f"环境不可信（{rep['env'].get('reason')}），仅锁定不依赖上游的维度，"
                f"综合分留空；来源 {d.name}",
    }
    bp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {suite} 部分基线 <- {d.name}")
    print("  " + "、".join(f"{k}={'—' if v is None else round(v, 4)}"
                          for k, v in (rep.get("scores") or {}).items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
