"""T2 解析单测：覆盖四个结构陷阱（规格书 3.3）与适量保留。数据全部来自真实语料，不手写菜谱。"""
from __future__ import annotations

import pytest

from cookrag.common.ids import to_dish_id
from cookrag.ingest.manifest import exclude_reason, load_manifest
from cookrag.ingest.parser import ParseError, parse_recipe
from cookrag.settings import get_settings

RAW = get_settings().raw_dir

pytestmark = pytest.mark.skipif(
    not (RAW / "manifest.json").exists(),
    reason="需要本地 HowToCook 语料；CI 干净检出不含 data/raw，跳过语料解析用例")


def _read(rel: str) -> str:
    return (RAW / rel).read_text(encoding="utf-8-sig")


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_manifest(RAW)


@pytest.fixture(scope="module")
def paths(manifest: dict) -> list[str]:
    return [f["path"] for f in manifest["files"]]


def test_template_and_example_excluded(manifest: dict) -> None:
    """陷阱四：模板与示例菜进 excluded，不进 files。"""
    file_paths = {f["path"] for f in manifest["files"]}
    excluded_paths = {e["path"] for e in manifest["excluded"]}
    assert any("template" in p for p in excluded_paths)
    # files 里不应有 template
    assert not any("template" in p for p in file_paths)
    # exclude_reason 规则可复现
    assert exclude_reason("dishes/template/x.md") is not None
    assert exclude_reason("dishes/meat_dish/示例菜.md") is not None
    assert exclude_reason("dishes/meat_dish/宫保鸡丁/宫保鸡丁.md") is None


def test_same_name_multiple_versions_distinct_id(paths: list[str]) -> None:
    """陷阱一：红烧肉多版本菜名相同，但 dish_id 必须互不相同。"""
    hongshao = [p for p in paths if "红烧肉" in p and p.endswith(".md")]
    assert len(hongshao) >= 2, f"语料里红烧肉版本数: {len(hongshao)}"
    ids = {to_dish_id(p) for p in hongshao}
    assert len(ids) == len(hongshao), "同名多版本 dish_id 被压成一个了"
    # 解析后 name 可重复，dish_id 不同
    recipes = [parse_recipe(p, _read(p)) for p in hongshao]
    names = {r.name for r in recipes}
    assert any("红烧肉" in n for n in names)
    assert len({r.dish_id for r in recipes}) == len(recipes)


def test_two_directory_forms(paths: list[str]) -> None:
    """陷阱二：meat_dish/X.md（单层）与 meat_dish/Y/Y.md（双层）都要能解析。"""
    one_level = [p for p in paths if p.startswith("dishes/meat_dish/") and p.count("/") == 2]
    two_level = [p for p in paths if p.startswith("dishes/meat_dish/") and p.count("/") == 3]
    assert one_level, "找不到单层目录形态的菜谱"
    assert two_level, "找不到双层目录形态的菜谱"
    r1 = parse_recipe(one_level[0], _read(one_level[0]))
    r2 = parse_recipe(two_level[0], _read(two_level[0]))
    assert r1.dish_id and r2.dish_id
    assert r1.ingredients or r1.steps
    assert r2.ingredients or r2.steps


def test_cross_category_duplicate_independent(paths: list[str]) -> None:
    """陷阱三：酸梅汤跨分类重复收录，各自是独立文档（dish_id 不同）。"""
    candidates = [p for p in paths if "酸梅汤" in p]
    cats = {p.split("/")[1] for p in candidates if p.startswith("dishes/")}
    if len(cats) >= 2:
        ids = {to_dish_id(p) for p in candidates}
        assert len(ids) == len(candidates), "跨分类重复应各自独立建文档"


FUZZY_MD = (
    "# 测试菜的做法\n\n"
    "## 计算\n\n"
    "- 盐 适量\n"
    "- 糖 5 克\n"
    "- 生抽 少许\n"
)


def test_shiliang_preserved() -> None:
    """铁律：原文'适量/少许'必须保留为 amount=None，不允许补成数字（规格 3.2 / 1.3）。"""
    r = parse_recipe("dishes/test/test.md", FUZZY_MD)
    by_name = {i.name: i for i in r.ingredients}
    assert by_name["盐"].amount is None and by_name["盐"].unit == "适量"
    assert by_name["生抽"].amount is None and by_name["生抽"].unit == "少许"
    # 有数字的仍正常解析，不能被模糊规则误伤
    assert by_name["糖"].amount == 5.0 and by_name["糖"].unit == "克"


def test_real_corpus_does_not_fabricate_amounts(paths: list[str]) -> None:
    """真实语料里无数值的用料必须保留为 None，不能被补成数字。"""
    total = none_amt = 0
    for p in paths:
        if not p.endswith(".md") or p.startswith("tips/"):
            continue
        r = parse_recipe(p, _read(p))
        for ing in r.ingredients:
            total += 1
            if ing.amount is None:
                none_amt += 1
    assert none_amt > 0, "语料应存在无数值用料，解析器不得统一补数字"
    # 比例应合理：大量菜谱用料本就有数字，None 占比不应异常偏高
    assert none_amt / total < 0.5


def test_parse_failure_raises() -> None:
    """无标题文本必须抛 ParseError（进 quarantine），不静默返回空对象。"""
    with pytest.raises(ParseError):
        parse_recipe("dishes/x.md", "没有标题的一段文字")


def test_total_time_prefers_sum_when_preamble_splits_stages():
    # 真实语料：农家一碗香「备菜 7 分钟，烹饪 10 分钟，总共约 17 分钟」
    from cookrag.ingest.parser import _parse_time
    assert _parse_time("预计备菜 7 分钟，烹饪 10 分钟，总共约 17 分钟就能出锅。") == 17
    assert _parse_time("从备料到出锅大约需要 1.5 小时") == 90
    assert _parse_time("焯水 2 分钟即可") == 2


def test_total_time_supports_chinese_numerals_and_units():
    from cookrag.ingest.enrich import parse_total_time
    assert parse_total_time("从切配到出锅大约一小时即可完成。") == 60
    assert parse_total_time("从准备到熬好大约需要两个小时。") == 120
    assert parse_total_time("仅需大约半 小时就能喝上。") == 30
    assert parse_total_time("前后仅需大约一 刻钟。") == 15
    # 「十分友好」不是十分钟
    assert parse_total_time("这道菜对新手十分友好，全程旺火快炒。") is None


def test_derived_labels_only_use_explicit_text():
    from cookrag.ingest.enrich import derive_cuisine, derive_flavor, derive_servings, derive_tools
    cuisine, ev = derive_cuisine(
        "小炒黄牛肉", "这道湘味小炒以大火爆炒，极具湖南风味。")
    assert cuisine == ["湘菜"] and "湘味" in ev["湘菜"]
    assert derive_cuisine("蒜香黄油虾", "这是一道经典的西式海鲜菜。")[0] == ["西式"]

    flavor, _ = derive_flavor("烤鱼", "这道川味烤鱼麻辣鲜香。")
    assert "辣" in flavor and "鲜" in flavor
    # 贴士里「可选加辣」不算菜本身口味
    assert derive_flavor("番茄汤", "酸甜开胃。", ["喜欢辣味可加辣椒"])[0] == ["酸甜"]

    tools, _ = derive_tools("无需烤箱，放入微波炉加热。", [])
    assert "微波炉" in tools and "烤箱" not in tools
    assert derive_servings("每 2 份：盐 3g") == 2
    assert derive_servings("每次制作前确定份数，每份：盐 3g") == 1


def test_parse_recipe_fills_derived_metadata():
    md = (
        "# 湘味测试菜的做法\n\n"
        "这是一道湘味家常菜，麻辣鲜香，从切配到出锅大约二十分钟。\n\n"
        "预估烹饪难度：★★\n\n"
        "## 必备原料和工具\n\n"
        "工具：微波炉\n\n"
        "## 计算\n\n每 2 份：\n- 牛肉 200g\n\n"
        "## 操作\n\n1. 放入微波炉加热 5 分钟。\n"
    )
    r = parse_recipe("dishes/meat_dish/湘味测试菜.md", md)
    assert r.time_minutes == 20
    assert r.servings == 2
    assert r.cuisine == ["湘菜"]
    assert "辣" in r.flavor
    assert "微波炉" in r.tools
