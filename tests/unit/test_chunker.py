"""T3 切块单测（规格书 3.4）：块类型覆盖、chunk_id 确定性、父路径、tips 知识块。"""
from __future__ import annotations

from cookrag.common.models import Ingredient, Recipe, Step
from cookrag.ingest.chunker import chunk_recipe


def _recipe(**kw) -> Recipe:
    base = dict(
        dish_id="meat_dish/test/test", name="测试菜", display_name="测试菜",
        category=["meat_dish"], source_path="dishes/meat_dish/test/test.md", sha256="x",
        ingredients=[Ingredient(name="盐", amount=5.0, unit="克", group="调料")],
        steps=[Step(index=1, action="热油下盐", heat="小火")],
        tips=["不要糊"], intro="一道测试菜",
    )
    base.update(kw)
    return Recipe.model_validate(base)


def test_chunk_types_for_dish() -> None:
    chunks = chunk_recipe(_recipe())
    kinds = {c.kind for c in chunks}
    assert {"dish_card", "ingredient_block", "step_block", "tips_block"} <= kinds
    # dish_id 必须落到每个块上（跨库一致）
    assert all(c.dish_id == "meat_dish/test/test" for c in chunks)


def test_chunk_id_deterministic() -> None:
    """同一菜谱重跑切块，chunk_id 不变（索引幂等的前提）。"""
    r = _recipe()
    c1 = {c.chunk_id for c in chunk_recipe(r)}
    c2 = {c.chunk_id for c in chunk_recipe(r)}
    assert c1 == c2
    assert len(c1) == len(chunk_recipe(r))


def test_parent_path_preserved() -> None:
    chunks = chunk_recipe(_recipe())
    step = next(c for c in chunks if c.kind == "step_block")
    assert "meat_dish" in step.parent_path
    assert "测试菜" in step.parent_path


def test_tips_become_knowledge_blocks() -> None:
    r = _recipe(dish_id="tips/advanced/x", category=["tips"], intro="## 一\n内容A\n## 二\n内容B")
    chunks = chunk_recipe(r)
    assert all(c.kind == "knowledge_block" for c in chunks)
    assert len(chunks) >= 2  # 按 ## 切开
