"""ID 生成规则（规格书 1.4 / 3.3）：dish_id 用相对路径，不拿菜名当主键。"""
from __future__ import annotations

import hashlib
from pathlib import Path


def to_dish_id(rel_path: str | Path) -> str:
    """相对路径去掉 dishes/ 前缀与 .md 后缀即为 dish_id。

    例：dishes/meat_dish/红烧肉/南派红烧肉.md -> meat_dish/红烧肉/南派红烧肉
        tips/advanced/油温判断技巧.md -> tips/advanced/油温判断技巧
    """
    p = Path(str(rel_path)).as_posix()
    if p.startswith("dishes/"):
        p = p[len("dishes/"):]
    if p.endswith(".md"):
        p = p[:-3]
    return p


def to_tip_id(rel_path: str | Path) -> str:
    """tips 语料的 id：保留 tips/ 前缀以与菜谱区分。"""
    p = Path(str(rel_path)).as_posix()
    if p.endswith(".md"):
        p = p[:-3]
    return p


def deterministic_id(*parts: str, length: int = 12) -> str:
    """由若干字段生成稳定短哈希，重跑不变（用于 chunk_id / community_id 前缀）。"""
    raw = "\x00".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def member_hash(member_ids: list[str]) -> str:
    """成员集合哈希前缀：排序后哈希，不随运行次序变化（规格书 10.5）。"""
    return deterministic_id(*sorted(member_ids), length=10)
