"""查询改写（规格 11.2 / T18）：触发条件写死，改写最多 3 条、每条 ≤40 字，保留原 query。

DECISION: 离线无 LLM，用规则模板改写（补全「怎么做/做法/家常做法」）。
现状如实描述：生产链路（orchestrator._judge_loop）采纳时直接取第一条候选
cands_q[0]，不做命中数比较；1.2× 判据的 should_adopt 目前只有 eval/rewrite
在用（离线评估采纳率），不参与线上选取。非离线时由 llm/rewrite 增强。
"""
from __future__ import annotations

import re
from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("agentic.rewrite")
_MAX_CANDIDATES = 3
_MAX_LEN = 40
_TEMPLATES = ["{q}怎么做", "{q}的做法", "{q}的家常做法"]
_VAGUE = re.compile(r"(吃什么|做什么|做啥|来点|推荐|有什么)")


def _triggers() -> dict[str, Any]:
    s = get_settings()
    cfg = s.app_cfg.get("rewrite", {}) if s.app_cfg else {}
    return {
        "short_query_min_chars": int(cfg.get("short_query_min_chars", 4)),
        "vague": cfg.get("vague", True),
        "adopt_factor": float(cfg.get("adopt_factor", 1.2)),
    }


def should_rewrite(query: str) -> tuple[bool, str]:
    t = _triggers()
    if len(query.strip()) < t["short_query_min_chars"]:
        return True, "short_query"
    if t["vague"] and _VAGUE.search(query):
        return True, "vague"
    if re.search(r"(怎么做|做法|步骤|教程)$", query):
        return False, "already_specific"
    return False, "no_trigger"


def rewrite(query: str) -> list[str]:
    """生成 ≤3 条改写候选，每条 ≤40 字，原 query 不在其中（保留在调用方）。"""
    out: list[str] = []
    for tpl in _TEMPLATES:
        c = tpl.format(q=query.strip())
        if len(c) <= _MAX_LEN and c not in out and c != query:
            out.append(c)
        if len(out) >= _MAX_CANDIDATES:
            break
    return out


def should_adopt(original_hits: int, rewritten_hits: int) -> bool:
    """命中数提升 ≥ adopt_factor 才采纳，否则回退。"""
    factor = _triggers()["adopt_factor"]
    if original_hits <= 0:
        return rewritten_hits > 0
    return rewritten_hits >= original_hits * factor
