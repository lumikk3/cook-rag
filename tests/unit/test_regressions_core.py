"""核心回归（2026-12 审查修复项）：

- 超长块拆半丢末字符（奇数长度）；
- 图谱 ALIAS_OF 边的 chunk_id 因运算符优先级变成 dict；
- 社区重编号/会话键桶/菜谱缓存等基础行为。
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from cookrag.common.models import Ingredient, Recipe, Step
from cookrag.ingest.chunker import MAX_BLOCK_CHARS, chunk_recipe
from cookrag.settings import get_settings


def _recipe(action: str) -> Recipe:
    return Recipe.model_validate(dict(
        dish_id="meat_dish/unit/unit", name="单元菜", display_name="单元菜",
        category=["meat_dish"], source_path="dishes/meat_dish/unit/unit.md",
        sha256="x",
        ingredients=[Ingredient(name="盐", amount=5.0, unit="克", group="调料")],
        steps=[Step(index=1, action=action, heat="小火")],
        tips=[],
        intro="简介",
    ))


def test_overlong_step_split_keeps_every_char() -> None:
    """超过 MAX_BLOCK_CHARS 且总长为奇数时，旧实现拆两半会丢最后一个字符。"""
    prefix = "单元菜 步骤1："
    action = "盐" * (MAX_BLOCK_CHARS + 1 - len(prefix))  # 总长 MAX_BLOCK_CHARS+1（奇数）
    chunks = chunk_recipe(_recipe(action))
    step_text = "".join(c.text for c in chunks if c.kind == "step_block")
    assert step_text == prefix + action  # 两半拼接恰好覆盖原文，不缺字符


def test_alias_edge_chunk_id_is_string_not_dict() -> None:
    """ALIAS_OF 边的 chunk_id 曾是表达式优先级错误导致的 dict，写 Neo4j 会炸。"""
    from cookrag.graph.extract import _alias_edges

    recipes = [
        {"dish_id": "a/红烧肉", "display_name": "红烧肉", "source_path": "dishes/a/红烧肉.md"},
        {"dish_id": "b/红烧肉", "display_name": "红烧肉", "source_path": "dishes/b/红烧肉.md"},
    ]
    chunks = {"b/红烧肉": [{"chunk_id": "c2", "kind": "dish_card"}]}
    edges = _alias_edges(recipes, chunks)
    assert len(edges) == 1
    assert edges[0]["chunk_id"] == "c2"  # 字符串；旧实现这里是 chunk dict
    assert edges[0]["rel_type"] == "ALIAS_OF"
    assert edges[0]["head"] == "b/红烧肉"
    assert edges[0]["tail"] == "a/红烧肉"


@pytest.mark.skipif(
    not (get_settings().processed_dir / "recipes.jsonl").exists()
    or not (get_settings().processed_dir / "chunks.jsonl").exists(),
    reason="需要先构建 data/processed（python scripts/build_index.py）",
)
def test_alias_edges_have_string_chunk_id() -> None:
    """整库抽取：所有三元组的 chunk_id 必须是字符串或 None。"""
    from cookrag.graph.extract import extract_all

    triples = extract_all()
    assert triples
    bad = [t for t in triples
           if t.get("chunk_id") is not None and not isinstance(t.get("chunk_id"), str)]
    assert bad == []


def test_renumber_accepts_str_labels_and_sizes_are_consistent() -> None:
    from cookrag.graph.community import _renumber, _sizes

    out = _renumber({"a": "x", "b": "x", "c": "y"})
    assert out == {"a": 0, "b": 0, "c": 1}
    assert _sizes(out) == {0: 2, 1: 1}


def test_session_key_buckets_by_uid() -> None:
    from cookrag.memory.store import session_key

    assert session_key("u1", "s1") == "session:u1:s1"
    assert session_key(None, "s1") == "session:anon:s1"


def test_load_recipes_cached_by_mtime(tmp_path, monkeypatch) -> None:
    from cookrag.tools import recipe as recipe_mod

    p = tmp_path / "recipes.jsonl"
    p.write_text('{"dish_id": "a", "name": "A"}\n{"dish_id": "b", "name": "B"}\n',
                 encoding="utf-8")
    monkeypatch.setattr(
        recipe_mod, "get_settings", lambda: SimpleNamespace(processed_dir=tmp_path))
    recipe_mod._recipes_cache.clear()

    first = recipe_mod._load_recipes()
    assert set(first) == {"a", "b"}
    assert recipe_mod._load_recipes() is first  # 命中缓存：同一对象

    p.write_text('{"dish_id": "c", "name": "C"}\n', encoding="utf-8")
    future = time.time() + 5
    os.utime(p, (future, future))
    second = recipe_mod._load_recipes()
    assert set(second) == {"c"}  # mtime 变了才重载
