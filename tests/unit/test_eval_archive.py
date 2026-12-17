"""归档元数据：运行参数不能被报告里的 env 覆盖，否则复现时看不出用了哪些开关。"""
from __future__ import annotations

import json
from pathlib import Path

from cookrag.eval.archive import Archiver


def test_meta_keeps_run_env_separate_from_env_reliability(tmp_path):
    arc = Archiver(tmp_path, repo=tmp_path)
    report = {
        "composite": {"score": 90.0, "blocked": False},
        "scores": {"retrieval": 1.0},
        "env": {"reliable": True, "reason": ""},
        "quality_gates": {},
    }
    meta = arc.create_run(
        report=report, markdown="# r", suite="full",
        env={"no_vlm": True, "stable_fast": True, "llm_model_fast": "main"},
    )

    assert meta["env"]["reliable"] is True
    assert meta["run_env"]["no_vlm"] is True
    assert meta["run_env"]["stable_fast"] is True
    saved = json.loads((Path(meta["report_dir"]) / "meta.json").read_text(
        encoding="utf-8"))
    assert saved["run_env"]["llm_model_fast"] == "main"
