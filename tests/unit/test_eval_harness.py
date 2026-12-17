"""评测底座：单条 case 的意外异常必须被记录，不能带走整批。"""
from __future__ import annotations

import pytest

from cookrag.eval import harness


class _BoomOrch:
    async def run(self, *a, **k):
        raise RuntimeError("boom")
        yield {}


@pytest.mark.asyncio
async def test_run_case_records_unexpected_crash(monkeypatch):
    monkeypatch.setattr(harness, "Orchestrator", lambda: _BoomOrch())
    rec = await harness.run_case("红烧肉怎么做")
    assert rec["error"]["code"] == "E_EVAL_CASE"
    assert "boom" in rec["error"]["message"]
    assert rec["answer"] == ""
