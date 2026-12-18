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


def test_time_limit_chinese_numerals():
    # 「一小时内」不解析的话，配餐会把 90 分钟的汤塞进 60 分钟方案
    assert classify_rule("一家四口一小时内做两荤一素一汤").entities.time_limit == 60
    assert classify_rule("半小时能做的快手菜").entities.time_limit == 30
    assert classify_rule("四十五分钟搞定的菜").entities.time_limit == 45
    assert classify_rule("60分钟能做好的菜").entities.time_limit == 60
    assert classify_rule("一家四口晚饭怎么配").entities.servings == 4


def test_classify_substitute():
    assert classify_rule("没有料酒可以用什么代替").type.value == "ingredient_substitute"


def test_default_is_recommend():
    r = classify_rule("有牛肉和土豆能做什么")
    assert r.type.value == "recipe_recommend"


def test_sleep_caffeine_question_is_knowledge():
    # 「晚上喝一杯会不会影响睡眠」曾被判 out_of_scope 直接拒绝；奶茶/咖啡因属于饮食知识
    assert classify_rule("晚上喝一杯会不会影响睡眠").type.value == "knowledge_query"


def test_side_dish_maps_to_vegetable():
    from cookrag.intent.lexicon import infer_categories
    assert infer_categories("咸粥配什么小菜比较好") == ["vegetable_dish"]


def test_only_tool_becomes_filter_constraint():
    # 「厨房只有烤箱」应限定厨具；「微波炉热一下」只是做法，不能锁死候选
    assert classify_rule("厨房只有烤箱没有炒锅能做哪些菜").entities.tools == ["烤箱"]
    assert classify_rule("前一晚做好第二天微波炉热，推荐两个菜").entities.tools == []


def test_technique_questions_with_dish_are_detail_not_meal_plan():
    # 「先炸还是先炖、还有收汁火候」里的「顺序」曾把菜名题误判成配餐；
    # 菜名 + 具体技法追问应走 recipe_detail，并只加词级晚交互、不拉图谱。
    from cookrag.agentic.router import complexity, plan_channels
    from cookrag.intent.classifier import classify_rule

    cases = (
        ("糖醋排骨怎么调汁才挂得住，先炸还是先炖哪个顺序更对，还有收汁火候怎么把握",
         "糖醋排骨"),
        ("水煮肉片的肉片怎么处理才嫩，和直接下锅比差在哪，另外最后泼的油要多热",
         "水煮肉片"),
    )
    for q, dish in cases:
        r = classify_rule(q)
        assert r.type.value == "recipe_detail", q
        assert r.entities.dish_name == dish
        score, _ = complexity(q, conf=r.confidence, constraints=0)
        plan = plan_channels(
            r.type.value, uncertain=False, has_dish=True,
            has_ingredients=bool(r.entities.ingredients), has_entities=False,
            complexity_score=score, query=q)
        assert plan.channels == ["vector", "keyword", "colbert"], (q, plan.channels)
        assert plan.graph_mode == "off"


def test_tool_word_is_not_promoted_to_dish_name():
    # 「微波炉蛋糕」是菜名，「微波炉热一下」里的微波炉只是工具；
    # 模糊匹配曾把「微波炉」本身当菜名，导致带饭题召回一堆微波炉甜点。
    assert classify_rule("微波炉蛋糕怎么做").entities.dish_name == "微波炉蛋糕"
    for q in ("微波炉怎么用", "带饭上班，第二天微波炉热，不要汤汤水水"):
        assert classify_rule(q).entities.dish_name is None, q


def test_tool_safety_question_is_knowledge_not_dish():
    r = classify_rule("微波炉怎么加热食物比较安全")
    assert r.type.value == "knowledge_query"
    assert r.entities.dish_name is None
