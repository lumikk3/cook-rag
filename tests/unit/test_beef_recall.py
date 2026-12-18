"""食材渴望召回回归：牛肉不能被当成菜名，也不能漏掉牛里脊。"""
from __future__ import annotations

import pytest

from cookrag.common.models import Filters, Hit
from cookrag.intent.classifier import classify_rule
from cookrag.retrieval.ingredient_family import dish_satisfies, has_ingredient
from cookrag.retrieval.pipeline import RetrievalPipeline
from cookrag.settings import get_settings
from cookrag.tools.registry import make_filters

HAS_CORPUS = (get_settings().processed_dir / "recipes.jsonl").exists()
NEED_CORPUS = pytest.mark.skipif(
    not HAS_CORPUS,
    reason="需要本地构建的 recipes.jsonl；CI 干净检出不含语料，跳过数据依赖用例")


@NEED_CORPUS
def test_beef_craving_is_ingredient_not_dish():
    r = classify_rule("我今天想吃牛肉，有没有什么推荐的菜品")
    assert r.entities.dish_name is None
    assert "牛肉" in r.entities.ingredients
    assert "没有" not in r.entities.ingredients
    assert make_filters(r.entities).include_ingredients == ["牛肉"]


@NEED_CORPUS
def test_beef_craving_variants():
    for q in ("想吃点牛肉", "来点牛肉", "牛肉怎么做"):
        r = classify_rule(q)
        assert "牛肉" in r.entities.ingredients, q


@NEED_CORPUS
def test_real_dish_name_still_wins():
    r = classify_rule("小炒黄牛肉怎么做")
    assert r.entities.dish_name == "小炒黄牛肉"
    assert "牛肉" not in r.entities.ingredients


def test_family_expands_cut_names():
    assert has_ingredient(["牛里脊"], "牛肉")
    assert has_ingredient(["牛腩"], "牛肉")
    assert has_ingredient(["肥牛卷"], "牛肉")
    assert not has_ingredient(["牛奶"], "牛肉")


def test_seasoning_is_not_a_main_ingredient():
    # 「黑椒混合牛排调味料」不能把羊排算成牛肉菜
    assert not has_ingredient(["黑椒混合牛排调味料"], "牛肉")
    assert has_ingredient(["黑椒混合牛排调味料"], "牛肉", include_seasoning=True)


def test_seafood_exclusion_covers_fish():
    assert has_ingredient(["鳕鱼"], "海鲜")
    assert has_ingredient(["虾仁"], "海鲜")
    # 鱼香肉丝没有鱼
    assert not has_ingredient(["鱼香汁"], "海鲜")


def test_dish_satisfies_hard_constraints():
    beef = {"category": ["meat_dish"], "time_minutes": None, "tools": [],
            "ingredients": [{"name": "牛里脊"}, {"name": "小米椒"}, {"name": "芹菜"}]}
    f = Filters(include_ingredients=["牛肉"], exclude_ingredients=["海鲜", "蒜"])
    assert dish_satisfies(beef, f)
    # 未知时长的菜不能算「30 分钟内」
    assert not dish_satisfies(beef, f.model_copy(update={"max_time_minutes": 30}))
    pork = {"category": ["meat_dish"], "time_minutes": 10, "tools": [],
            "ingredients": [{"name": "面条"}, {"name": "猪肉末"}]}
    assert not dish_satisfies(pork, f)
    fish = {"category": ["aquatic"], "time_minutes": 10, "tools": [],
            "ingredients": [{"name": "鳕鱼"}]}
    assert not dish_satisfies(fish, f)


def test_cheap_rank_prefers_main_ingredient():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "meat_dish/小炒黄牛肉": {"ingredient_names": ["牛里脊", "芹菜", "小米椒"]},
        "staple/韩式拌饭": {"ingredient_names": ["米饭", "鸡蛋", "火锅牛肉卷", "豆芽"]},
        "meat_dish/炸酱面": {"ingredient_names": ["面条", "猪肉末", "黄瓜"]},
    }
    hits = [
        Hit(dish_id="staple/韩式拌饭", channel="keyword", score=0.03),
        Hit(dish_id="meat_dish/炸酱面", channel="keyword", score=0.02),
        Hit(dish_id="meat_dish/小炒黄牛肉", channel="keyword", score=0.01),
    ]
    ranked = pipe._cheap_rank(hits, Filters(include_ingredients=["牛肉"]), [])
    assert ranked[0].dish_id == "meat_dish/小炒黄牛肉"
    assert ranked[-1].dish_id == "meat_dish/炸酱面"


def test_cheap_rank_prefers_more_ingredient_coverage():
    # 多食材问句里，牛肉+土豆都命中的菜要排到只命中一个的前面
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "soup/牛肉土豆汤": {"ingredient_names": ["牛肉", "土豆"]},
        "vegetable_dish/酸辣土豆丝": {"ingredient_names": ["土豆", "大蒜"]},
        "meat_dish/牛排": {"ingredient_names": ["牛排", "黑胡椒"]},
    }
    hits = [
        Hit(dish_id="vegetable_dish/酸辣土豆丝", channel="keyword", score=0.03),
        Hit(dish_id="meat_dish/牛排", channel="keyword", score=0.02),
        Hit(dish_id="soup/牛肉土豆汤", channel="keyword", score=0.01),
    ]
    ranked = pipe._cheap_rank(hits, Filters(include_ingredients=["牛肉", "土豆"]), [])
    assert ranked[0].dish_id == "soup/牛肉土豆汤"


def test_cheap_rank_ignores_graph_score_scale():
    # 图命中带的是图相关度（约 1.0），语义命中是 RRF 分（约 0.03）。
    # 两者直接混排会让图候选占满 cross-encoder 候选，知识/明确菜名的 gold 被截掉。
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "tips/advanced/油温判断技巧": {"ingredient_names": []},
        "meat_dish/山西过油肉": {"ingredient_names": ["猪肉"]},
        "aquatic/黄油煎虾": {"ingredient_names": ["虾"]},
    }
    hits = [
        Hit(dish_id="aquatic/黄油煎虾", channel="graph", score=1.035),
        Hit(dish_id="tips/advanced/油温判断技巧", channel="keyword", score=0.053),
        Hit(dish_id="meat_dish/山西过油肉", channel="keyword", score=0.046),
    ]
    ranked = pipe._cheap_rank(hits, Filters(), ["aquatic/黄油煎虾"])
    assert ranked[0].dish_id == "tips/advanced/油温判断技巧"
    assert ranked[-1].dish_id == "aquatic/黄油煎虾"


@NEED_CORPUS
def test_metadata_recall_respects_ingredient_and_exclusion():
    from cookrag.retrieval.pipeline import RetrievalPipeline as RP

    pipe = object.__new__(RP)
    pipe.s = get_settings()
    pipe.cfg = pipe.s.retrieval_cfg
    pipe._meta_cache = None
    hits = pipe._metadata_recall(
        Filters(include_ingredients=["西红柿"], exclude_ingredients=["鸡蛋"]),
        include_knowledge=False, vegetarian=False)
    assert hits
    meta = pipe._meta()
    for h in hits:
        names = meta[h.dish_id]["ingredient_names"]
        assert has_ingredient(names, "西红柿")
        assert not has_ingredient(names, "鸡蛋", include_seasoning=True)


def test_cheap_rank_uses_derived_cuisine_for_profile_preference():
    # 画像里写「偏好湘菜」，菜谱元数据里没有菜系字段时永远加不上分；
    # 派生 cuisine 后小炒黄牛肉应排到同样含牛肉但无湘菜标签的菜前面。
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "meat_dish/小炒黄牛肉": {"ingredient_names": ["牛里脊", "芹菜"],
                              "cuisine": ["湘菜"], "name": "小炒黄牛肉"},
        "meat_dish/黑椒牛柳": {"ingredient_names": ["牛肉", "洋葱"],
                            "cuisine": [], "name": "黑椒牛柳"},
    }
    hits = [
        Hit(dish_id="meat_dish/黑椒牛柳", channel="keyword", score=0.03),
        Hit(dish_id="meat_dish/小炒黄牛肉", channel="keyword", score=0.02),
    ]
    ranked = pipe._cheap_rank(hits, Filters(include_ingredients=["牛肉"]),
                              pinned=[], preference_terms=["湘菜"])
    assert ranked[0].dish_id == "meat_dish/小炒黄牛肉"
