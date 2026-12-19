"""开放式约束：查询映射、菜谱标签与真实评测过滤。"""
from __future__ import annotations

import pytest

from cookrag.common.models import Filters, Hit
from cookrag.eval.real import _row_filters
from cookrag.intent.classifier import _extract_entities, _load_dish_names
from cookrag.retrieval.constraints import (
    derive_recipe_tags,
    expand_query,
    knowledge_terms,
    soft_constraints,
)
from cookrag.retrieval.ingredient_family import canonicalize
from cookrag.retrieval.pipeline import RetrievalPipeline
from cookrag.settings import get_settings

HAS_CORPUS = (get_settings().processed_dir / "recipes.jsonl").exists()
NEED_CORPUS = pytest.mark.skipif(not HAS_CORPUS, reason="需要本地语料")


def test_soft_constraints_mapping():
    s = soft_constraints("给老人做，软烂一点，少盐，有肉有菜")
    assert {"清淡", "软烂", "有肉有菜"} <= set(s.prefer_tags)
    s = soft_constraints("带饭上班，第二天微波炉热，不要汤汤水水")
    assert "适合复热" in s.prefer_tags and "有肉有菜" in s.prefer_tags
    assert "下饭" in s.prefer_tags and "快手" in s.prefer_tags
    assert set(s.prefer_categories) == {"meat_dish", "aquatic"}
    assert set(s.exclude_categories) == {"soup", "drink"}
    assert s.normalized_query and "微波炉" not in s.normalized_query
    s = soft_constraints("想吃面，但不想揉面，15 分钟")
    assert "快手" in s.prefer_tags
    assert "揉面" in s.avoid_step_terms
    assert expand_query("老人软烂", ["软烂"]).endswith("软烂 软嫩 炖 蒸")
    # 一荤一素是整桌结构，不能要求每道菜都同时有肉有菜
    assert "有肉有菜" not in soft_constraints("两个人吃，一荤一素，半小时内搞定").prefer_tags


def test_knowledge_terms_expand_safety_group():
    terms = knowledge_terms("生熟案板要分开吗")
    assert "生熟" in terms and "食品安全" in terms


@NEED_CORPUS
def test_recipe_tags_are_explicit_and_conservative():
    from cookrag.tools.recipe import _load_recipes

    rows = _load_recipes()
    dong = rows["meat_dish/冬瓜酿肉/冬瓜酿肉"]
    assert {"有肉有菜", "软烂"} <= derive_recipe_tags(dong)
    cola = rows["meat_dish/可乐鸡翅"]
    assert "软烂" in derive_recipe_tags(cola)


@NEED_CORPUS
def test_real_eval_filters_include_classifier_ingredients():
    ent = _extract_entities("想吃面，但不想揉面，15 分钟", _load_dish_names())
    f = _row_filters({"max_time": 15}, ent)
    assert f.max_time_minutes == 15
    assert "面" in f.include_ingredients


def test_cheap_rank_boosts_preferred_tags():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "meat_dish/普通菜": {"ingredient_names": [], "tags": {"适合复热"}},
        "meat_dish/便当菜": {"ingredient_names": [], "tags": {"适合复热", "有肉有菜"}},
    }
    hits = [
        Hit(dish_id="meat_dish/普通菜", channel="keyword", score=0.05),
        Hit(dish_id="meat_dish/便当菜", channel="keyword", score=0.04),
    ]
    ranked = pipe._cheap_rank(hits, Filters(), [], None,
                              ["适合复热", "有肉有菜"])
    assert ranked[0].dish_id == "meat_dish/便当菜"


def test_filter_used_citations_only_mentions_named_sources():
    from cookrag.common.models import Citation
    from cookrag.orchestrator.answer import filter_used_citations

    cits = [Citation(dish_id="a", display_name="可乐鸡翅", source_path="a"),
            Citation(dish_id="b", display_name="红烧肉", source_path="b")]
    used = filter_used_citations("推荐可乐鸡翅，甜口下饭。", cits)
    assert [c.dish_id for c in used] == ["a"]
    # 答案没点名菜时不能把出处清零，否则前端显示「无引用」
    assert [c.dish_id for c in filter_used_citations("没有提到菜名。", cits)] == ["a", "b"]


def test_exact_dish_name_matching_ignores_tools_and_tips():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "vegetable_dish/洋葱炒鸡蛋/洋葱炒鸡蛋": {"name": "洋葱炒鸡蛋", "is_dish": True},
        "vegetable_dish/西红柿炒鸡蛋": {"name": "西红柿炒鸡蛋", "is_dish": True},
        "tips/learn/微波炉": {"name": "微波炉", "is_dish": False},
        "breakfast/微波炉蛋糕": {"name": "微波炉蛋糕", "is_dish": True},
        "staple/电饭煲蒸米饭": {"name": "电饭煲蒸米饭", "is_dish": True,
                             "tools": ["电饭煲"]},
        "staple/煮锅蒸米饭": {"name": "煮锅蒸米饭", "is_dish": True,
                           "tools": ["煮锅"]},
    }
    assert pipe._exact_dish("洋葱炒鸡蛋要放多少盐") == "vegetable_dish/洋葱炒鸡蛋/洋葱炒鸡蛋"
    assert pipe._exact_dish("微波炉蛋糕怎么做") == "breakfast/微波炉蛋糕"
    assert pipe._exact_dish("微波炉怎么用") is None
    assert pipe._exact_dish("只有一个电饭煲，蒸米饭水要放多少") == "staple/电饭煲蒸米饭"
    assert canonicalize("番茄炒蛋") == "西红柿炒蛋"
    assert pipe._exact_dish("番茄炒蛋咋做才能出汤") == "vegetable_dish/西红柿炒鸡蛋"


def test_post_filter_applies_soft_avoid_and_excluded_categories():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "staple/手擀面": {"category": ["staple"], "ingredients": "", "time": 20,
                          "difficulty": 2, "ingredient_names": ["面粉"],
                          "steps": "揉面、擀面", "step_texts": ["揉面、擀面"],
                          "tip_texts": [], "intro": "", "knowledge": "",
                          "is_knowledge": False, "is_dish": True, "tools": [],
                          "cuisine": [], "flavor": [], "tags": set()},
        "soup/汤面": {"category": ["soup"], "ingredients": "", "time": 20,
                      "difficulty": 2, "ingredient_names": ["面条"],
                      "steps": "煮面", "step_texts": ["煮面"], "tip_texts": [],
                      "intro": "", "knowledge": "", "is_knowledge": False,
                      "is_dish": True, "tools": [], "cuisine": [], "flavor": [],
                      "tags": set()},
    }
    hits = [Hit(dish_id="staple/手擀面", channel="keyword", score=0.1),
            Hit(dish_id="soup/汤面", channel="keyword", score=0.1)]
    out, _ = pipe._post_filter(hits, Filters(), include_knowledge=False,
                               vegetarian=False, avoid_step_terms=["揉面"],
                               exclude_categories=["soup"])
    assert out == []


def _meta_row(**kw):
    base = {"category": ["staple"], "ingredients": "", "time": 10, "difficulty": 1,
            "ingredient_names": [], "steps": "", "step_texts": [], "tip_texts": [],
            "intro": "", "knowledge": "", "is_knowledge": False, "is_dish": True,
            "tools": [], "cuisine": [], "flavor": [], "tags": set()}
    base.update(kw)
    return base


def test_post_filter_avoids_hemian_false_positive():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "staple/炒方便面/炒方便面": _meta_row(
            name="炒方便面", ingredient_names=["方便面用量为"],
            steps="将面汤和面分离。", step_texts=["将面汤和面分离。"]),
        "staple/手擀面": _meta_row(
            name="手擀面", ingredient_names=["面粉"],
            steps="先和面，再擀面。", step_texts=["先和面，再擀面。"]),
    }
    hits = [Hit(dish_id="staple/炒方便面/炒方便面", channel="keyword", score=0.1),
            Hit(dish_id="staple/手擀面", channel="keyword", score=0.1)]
    out, _ = pipe._post_filter(hits, Filters(), include_knowledge=False,
                               vegetarian=False, avoid_step_terms=["和面"])
    assert [h.dish_id for h in out] == ["staple/炒方便面/炒方便面"]


def test_include_ingredient_matches_dish_name_suffix():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "semi-finished/半成品意面": _meta_row(
            name="半成品意面", category=["semi-finished"],
            ingredient_names=["2 人 1 顿 520g（以半成品为准）"], time=2),
        "meat_dish/鱼香茄子/鱼香茄子": _meta_row(
            name="鱼香茄子", category=["meat_dish"], ingredient_names=["茄子"], time=15),
    }
    hits = [Hit(dish_id="semi-finished/半成品意面", channel="keyword", score=0.1),
            Hit(dish_id="meat_dish/鱼香茄子/鱼香茄子", channel="keyword", score=0.1)]
    out, _ = pipe._post_filter(hits, Filters(include_ingredients=["面"]),
                               include_knowledge=False, vegetarian=False)
    # 菜名末尾匹配解决半成品用料行没有名词的问题；鱼香茄子的「鱼」不算
    assert [h.dish_id for h in out] == ["semi-finished/半成品意面"]


def test_noodle_family_excludes_bread_and_starch():
    from cookrag.retrieval.ingredient_family import has_ingredient

    assert has_ingredient(["方便面用量为"], "面")
    assert has_ingredient(["快熟面"], "面")
    assert not has_ingredient(["面包"], "面")
    assert not has_ingredient(["面粉"], "面")
    assert not has_ingredient(["淀粉"], "面")
    assert not has_ingredient(["中粗辣椒面"], "面")
    assert not has_ingredient(["白面煎饼数量"], "面")


def test_row_tools_only_hard_when_exclusive():
    ent = _extract_entities("带饭上班，第二天微波炉热", _load_dish_names())
    soft = _row_filters({"tools": ["微波炉"],
                         "query": "带饭上班，第二天微波炉热"}, ent)
    assert soft.tools == []
    hard = _row_filters({"tools": ["微波炉"],
                         "query": "家里只有一个微波炉，能做什么饭"}, ent)
    assert hard.tools == ["微波炉"]


def test_cheap_rank_prefers_category_purity():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "meat_dish/茭白炒肉": {"ingredient_names": ["茭白", "猪肉"], "category": ["meat_dish"],
                             "tags": set()},
        "meat_dish/凉拌鸡丝": {"ingredient_names": ["鸡胸肉", "黄瓜"],
                             "category": ["meat_dish"], "tags": set()},
        "vegetable_dish/鸡蛋羹": {"ingredient_names": ["鸡蛋"], "category": ["vegetable_dish"],
                                "tags": set()},
        "vegetable_dish/蒜蓉西兰花": {"ingredient_names": ["西兰花", "蒜", "盐"],
                                  "category": ["vegetable_dish"], "tags": set()},
    }
    hits = [Hit(dish_id="meat_dish/茭白炒肉", channel="keyword", score=0.05),
            Hit(dish_id="meat_dish/凉拌鸡丝", channel="keyword", score=0.05)]
    ranked = pipe._cheap_rank(hits, Filters(category=["meat_dish"]), [], None, None)
    assert ranked[0].dish_id == "meat_dish/凉拌鸡丝"
    veg_hits = [Hit(dish_id="vegetable_dish/鸡蛋羹", channel="keyword", score=0.05),
                Hit(dish_id="vegetable_dish/蒜蓉西兰花", channel="keyword", score=0.05)]
    veg_ranked = pipe._cheap_rank(veg_hits, Filters(category=["vegetable_dish"]),
                                  [], None, None)
    assert veg_ranked[0].dish_id == "vegetable_dish/蒜蓉西兰花"


def test_meat_course_slots_include_aquatic():
    from cookrag.orchestrator.orchestrator import parse_course_slots

    slots = parse_course_slots("三菜一汤，四个人，别太油腻")
    meat = [s for s in slots if "荤" in s["goal"]]
    assert meat and all("aquatic" in s["categories"] for s in meat)


def test_cheap_rank_prefers_main_dish_categories_for_reheat():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "staple/蛋炒饭": {"ingredient_names": ["米饭", "鸡蛋"], "category": ["staple"],
                        "tags": {"适合复热", "有肉有菜"}},
        "meat_dish/香干肉丝": {"ingredient_names": ["香干", "猪肉"], "category": ["meat_dish"],
                           "tags": {"适合复热", "有肉有菜", "下饭"}},
    }
    hits = [Hit(dish_id="staple/蛋炒饭", channel="keyword", score=0.05),
            Hit(dish_id="meat_dish/香干肉丝", channel="keyword", score=0.05)]
    ranked = pipe._cheap_rank(hits, Filters(), [], None,
                              ["适合复热", "有肉有菜", "下饭"],
                              ["meat_dish", "vegetable_dish", "aquatic"])
    assert ranked[0].dish_id == "meat_dish/香干肉丝"


def test_foreign_dish_absent_requires_same_cuisine_name():
    from cookrag.agentic.judge import dish_absent

    names = {"空气炸锅脆皮现腌炸鸡", "韩式拌饭", "日式肥牛丼饭", "意式肉酱面"}
    assert dish_absent("韩式炸鸡", names)
    assert not dish_absent("韩式拌饭", names)
    assert not dish_absent("日式肥牛丼饭", names)
    assert not dish_absent("意式肉酱面", names)
