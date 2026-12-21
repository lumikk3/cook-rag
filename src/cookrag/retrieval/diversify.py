"""开放推荐的候选池随机化。

硬约束（类目/忌口/时间/食材）在检索侧已经过滤完，这里只调整合格候选的先后：
在相关度最高的 window 条内打乱，窗口外保持原序，避免同一问题每次都推同样几道。
"""
from __future__ import annotations

import random

from ..settings import get_settings


def _cfg() -> dict:
    return dict(get_settings().retrieval_cfg.get("recommendation") or {})


def shuffle_enabled() -> bool:
    return bool(_cfg().get("shuffle", True)) and get_settings().recommend_shuffle_enabled


def shuffle_pool(items: list, *, window: int | None = None) -> list:
    """打乱前 window 条的顺序并返回新列表；关闭随机时原样返回。"""
    if not shuffle_enabled() or len(items) <= 1:
        return list(items)
    w = int(window if window is not None else _cfg().get("window", 8))
    if w <= 1:
        return list(items)
    head = list(items[:w])
    random.shuffle(head)
    return head + list(items[w:])
