"""评估报告归档：一次跑测 = 一个目录 + 一行索引。

目录约定（root 默认 reports/eval）：

    reports/eval/
    ├── runs/
    │   ├── index.md            # 人读索引（编号倒序）
    │   ├── index.json          # 机器读索引
    │   ├── .seq                # 自增序号
    │   └── R0007_2026-12-15_1032_standard/
    │       ├── eval.md
    │       ├── eval.json
    │       └── meta.json
    └── legacy/                 # 早期裸时间戳报告

设计取舍：
1. 序号全局递增（R0001…），与套件无关，补零到 4 位，路径稳定可直接引用；
2. 索引每次从 runs/ 扫描重写，不依赖增量维护，坏一个目录也不会把索引带崩；
3. 序号分配用锁文件，避免并发跑出重号；锁超时则退化为「现有最大序号 + 1」。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

RUN_PREFIX = "R"


def _now() -> datetime:
    return datetime.now()


def _git_info(repo: Path) -> dict:
    def _run(*args: str) -> str:
        try:
            out = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                                 text=True, timeout=5)
            return (out.stdout or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    commit = _run("rev-parse", "--short", "HEAD")
    if not commit:
        return {}
    status = _run("status", "--porcelain")
    return {"git_commit": commit, "git_dirty": bool(status)}


class Archiver:
    def __init__(self, root: Path, repo: Path | None = None) -> None:
        self.root = root
        self.repo = repo or root.parents[1]
        self.runs = root / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)

    # ---------- 序号 ----------
    def _seq_file(self) -> Path:
        return self.runs / ".seq"

    def _read_seq(self) -> int:
        f = self._seq_file()
        if not f.exists():
            return 0
        try:
            return int(f.read_text(encoding="utf-8").strip() or 0)
        except ValueError:
            return 0

    def _max_existing(self) -> int:
        best = 0
        for d in self.runs.iterdir():
            if d.is_dir() and d.name.startswith(RUN_PREFIX):
                try:
                    best = max(best, int(d.name[1:5]))
                except ValueError:
                    continue
        return best

    def next_seq(self, timeout: float = 8.0) -> int:
        lock = self.runs / ".seq.lock"
        deadline = time.time() + timeout
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                if time.time() > deadline:  # 锁卡住：退回最大序号，保证能跑
                    return max(self._read_seq(), self._max_existing()) + 1
                time.sleep(0.05)
        try:
            seq = max(self._read_seq(), self._max_existing()) + 1
            self._seq_file().write_text(str(seq), encoding="utf-8")
            return seq
        finally:
            try:
                lock.unlink()
            except OSError:
                pass

    # ---------- 写入 ----------
    def create_run(self, *, report: dict, markdown: str, suite: str, tag: str = "",
                   trigger: str = "manual", changed_files: list[str] | None = None,
                   started_at: datetime | None = None,
                   duration_s: float | None = None,
                   env: dict | None = None) -> dict:
        seq = self.next_seq()
        started = started_at or _now()
        run_id = f"{RUN_PREFIX}{seq:04d}"
        name = f"{run_id}_{started.strftime('%Y-%m-%d_%H%M')}_{suite}"
        d = self.runs / name
        d.mkdir(parents=True, exist_ok=True)

        (d / "eval.md").write_text(markdown, encoding="utf-8")
        (d / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

        comp = report.get("composite") or {}
        delta = report.get("delta")
        # 调用方传入的是「运行参数」（模型、开关），报告里的 env 是「环境可信度」，
        # 两者同名会互相覆盖；分开存，才可复现这一轮到底用了什么口径。
        run_env = env or {}
        env = report.get("env") or {}
        quality = report.get("quality_gates") or {}
        env_bad = env.get("reliable") is False
        quality_bad = any(not v for v in quality.values())
        if comp.get("blocked"):
            gate = "blocked"
        elif env_bad:
            # 环境不可信：分数照算但不与基线比较，门禁记 degraded（不算通过也不算退步）
            gate = "degraded"
        elif quality_bad:
            gate = "failed"
        elif isinstance(delta, (int, float)) and delta < -2.0:
            gate = "failed"
        else:
            gate = "passed"

        meta = {
            "run_id": run_id,
            "seq": seq,
            "suite": suite,
            "tag": tag,
            "trigger": trigger,
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": _now().isoformat(timespec="seconds"),
            "duration_s": round(duration_s, 1) if duration_s else None,
            "changed_files": changed_files or [],
            "composite": comp.get("score"),
            "scores": report.get("scores"),
            "delta": delta,
            "baseline_score": report.get("baseline_score"),
            "gate": gate,
            "env_reliable": env.get("reliable"),
            "env_reason": env.get("reason") or "",
            "quality_gates": quality,
            "env": env or {},
            "run_env": run_env,
            "report_dir": str(d),
        }
        meta.update(_git_info(self.repo))
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        self.rebuild_index()
        return meta

    # ---------- 索引 ----------
    def _load_metas(self) -> list[dict]:
        out: list[dict] = []
        for d in self.runs.iterdir():
            if not (d.is_dir() and d.name.startswith(RUN_PREFIX)):
                continue
            mf = d / "meta.json"
            if not mf.exists():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                m.setdefault("report_dir", str(d))
                out.append(m)
            except json.JSONDecodeError:
                continue
        return sorted(out, key=lambda m: m.get("seq", 0), reverse=True)

    def rebuild_index(self) -> None:
        metas = self._load_metas()
        (self.runs / "index.json").write_text(
            json.dumps({"count": len(metas), "runs": metas}, ensure_ascii=False, indent=2),
            encoding="utf-8")

        lines = [
            "# 评估跑测索引",
            "",
            f"- 共 {len(metas)} 次；最新一次：" + (metas[0]["run_id"] if metas else "无"),
            "- 报告目录：`reports/eval/runs/<编号>_<日期>_<时分>_<套件>/`",
            "- 门禁：综合分较同套件基线跌 >2 分记 **失败**；安全硬门槛不过记 **阻断**；"
            "质量门（视觉错误硬答率）不过记 **失败**；环境不可信（上游超时率 >15%）记 **降级**，"
            "不与基线比较。",
            "",
            "| 编号 | 时间 | 套件 | 综合分 | Δ基线 | 门禁 | 耗时 | 触发 | 备注 | 报告 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        gate_txt = {"passed": "通过", "failed": "**失败**", "blocked": "**阻断**",
                    "degraded": "降级(环境不可信)"}
        for m in metas:
            dur = f"{m['duration_s']:.0f}s" if m.get("duration_s") else "—"
            delta = m.get("delta")
            if m.get("gate") == "degraded":
                delta_txt = "—（不与基线比）"
            else:
                delta_txt = "—" if delta is None else f"{delta:+.2f}"
            score = m.get("composite")
            tag = (m.get("tag") or "").replace("|", "/")
            changed = m.get("changed_files") or []
            note = tag or (f"改动 {len(changed)} 个文件" if changed else "")
            lines.append(
                f"| {m.get('run_id')} | {str(m.get('started_at', ''))[:16].replace('T', ' ')} "
                f"| {m.get('suite')} | {score if score is not None else '—'} | {delta_txt} "
                f"| {gate_txt.get(str(m.get('gate') or ''), m.get('gate'))} | {dur} "
                f"| {m.get('trigger')} | {note} "
                f"| [eval.md]({m['run_id']}_{Path(m['report_dir']).name.split('_', 1)[1]}/eval.md) |")
        (self.runs / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def latest(self) -> dict | None:
        metas = self._load_metas()
        return metas[0] if metas else None
