"""T5 意图单测：先筛后分的规则路径（离线可跑）。"""
from __future__ import annotations

import pytest

from cookrag.intent.classifier import classify_rule
from cookrag.intent.screen import screen


def test_screen_chitchat():
    assert screen("你好").type.value == "chitchat"


def test_screen_out_of_scope():
    assert screen("今天天气怎么样").type.value == "out_of_scope"


def test_screen_preference_exclusion():
    r = screen("我不吃香菜")
    assert r.type.value == "preference_update"
    assert "香菜" in r.entities.exclusions


def test_classify_recipe_detail_by_name():
    # 用一个语料里肯定存在的菜名（不硬编码路径，从数据加载）
    import json

    from cookrag.settings import get_settings
    names = set()
    p = get_settings().processed_dir / "recipes.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            names.add(json.loads(line)["display_name"])
    if not names:
        pytest.skip("recipes.jsonl 未生成，跳过菜名匹配用例")
    name = sorted(names, key=len, reverse=True)[0]
    r = classify_rule(f"{name}怎么做", names)
    assert r.type.value == "recipe_detail"
    assert r.entities.dish_name == name


def test_classify_meal_plan():
    assert classify_rule("给我安排一周减脂餐").type.value == "meal_plan"


def test_classify_portion():
    r = classify_rule("红烧肉做3人份")
    assert r.type.value == "portion_calc"
    assert r.entities.servings == 3


def test_classify_substitute():
    assert classify_rule("没有料酒可以用什么代替").type.value == "ingredient_substitute"


def test_default_is_recommend():
    r = classify_rule("有牛肉和土豆能做什么")
    assert r.type.value == "recipe_recommend"
