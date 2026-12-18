"""P0 正确性回归：复杂约束、子问题准入、反思交付与偏好排序。"""
from __future__ import annotations

from cookrag.agentic.checks import check_numbering
from cookrag.agentic.judge import JudgeVerdict
from cookrag.agentic.router import ChannelPlan
from cookrag.common.models import (
    Citation,
    Entities,
    Filters,
    Hit,
    IntentResult,
    IntentType,
    ToolResult,
)
from cookrag.orchestrator.orchestrator import (
    _answer_after_reflex,
    _inherit_parent_filters,
    _is_negated_ingredient,
)
from cookrag.retrieval.pipeline import RetrievalPipeline
from cookrag.retrieval.preference import preference_terms


def test_parent_hard_filters_are_inherited():
    sub = Filters(include_ingredients=["牛肉"], max_time_minutes=60,
                  max_difficulty=4)
    parent = Filters(max_time_minutes=30, max_difficulty=2,
                     tools=["微波炉"], category=["meat_dish"])
    merged = _inherit_parent_filters(sub, parent)
    assert merged.include_ingredients == ["牛肉"]
    assert merged.max_time_minutes == 30
    assert merged.max_difficulty == 2
    assert merged.tools == ["微波炉"]
    assert merged.category == []


def test_parent_category_is_not_copied_to_sub_questions():
    parent = Filters(category=["soup"])
    assert _inherit_parent_filters(Filters(), parent).category == []
    sub = Filters(category=["meat_dish"])
    assert _inherit_parent_filters(sub, parent).category == ["meat_dish"]


def test_numbering_allows_multiple_sections():
    answer = (
        "1. 番茄牛肉\n2. 手撕包菜\n\n"
        "红烧肉：\n1. 焯水\n2. 炒糖色\n\n"
        "汤：\n1. 烧开\n2. 下蛋花"
    )
    assert check_numbering(answer)[0] is True
    assert check_numbering("1. 第一步\n\n2. 第二步")[0] is True
    assert check_numbering("1. 第一步\n3. 跳号")[0] is False


def test_negated_ingredient_is_not_inherited():
    assert _is_negated_ingredient("湘菜家常菜（非牛肉）", "牛肉") is True
    assert _is_negated_ingredient("不要牛肉的菜", "牛肉") is True
    assert _is_negated_ingredient("牛肉除外", "牛肉") is True
    assert _is_negated_ingredient("其中一道要牛肉", "牛肉") is False


def test_preference_terms_expand_only_confirmed_items():
    items = [
        {"kind": "cuisine", "value": "湘菜", "status": "active"},
        {"kind": "like", "value": "辣", "status": "active"},
        {"kind": "cuisine", "value": "粤菜", "status": "pending"},
    ]
    terms = preference_terms(items)
    assert "湘菜" in terms and "湘味" in terms and "湖南" in terms
    assert "麻辣" in terms
    assert "粤菜" not in terms


def test_cheap_rank_boosts_profile_cuisine():
    pipe = object.__new__(RetrievalPipeline)
    pipe._meta_cache = {
        "meat_dish/小炒黄牛肉": {
            "name": "小炒黄牛肉", "ingredient_names": ["牛里脊", "芹菜"],
            "intro": "这道湘味小炒极具湖南风味，鲜辣劲爽",
        },
        "meat_dish/孜然牛肉": {
            "name": "孜然牛肉", "ingredient_names": ["牛肉", "青椒"],
            "intro": "一道香辣鲜嫩的家常小炒",
        },
    }
    hits = [
        Hit(dish_id="meat_dish/孜然牛肉", channel="keyword", score=0.03),
        Hit(dish_id="meat_dish/小炒黄牛肉", channel="keyword", score=0.03),
    ]
    ranked = pipe._cheap_rank(
        hits, Filters(include_ingredients=["牛肉"]), [],
        preference_terms=["湘菜", "湘味", "湖南"])
    assert ranked[0].dish_id == "meat_dish/小炒黄牛肉"


def test_failed_final_answer_is_not_delivered():
    text, blocked = _answer_after_reflex(
        "这道菜可以放花生。", ["constraints"], "这条我没把握，建议照原文核对。",
        "我对花生过敏", offline=False, reflex_mode="light")
    assert blocked is True
    assert text == "这条我没把握，建议照原文核对。"
    assert _answer_after_reflex(
        "正常答案", [], "", "随便问问", offline=False, reflex_mode="light") == ("正常答案", False)
    assert _answer_after_reflex(
        "格式有瑕疵但内容完整", ["numbering"], "", "随便问问",
        offline=False, reflex_mode="light") == ("格式有瑕疵但内容完整", False)
    assert _answer_after_reflex(
        "模板答案", ["numbering"], "", "随便问问",
        offline=True, reflex_mode="light") == ("模板答案", False)
    assert _answer_after_reflex(
        "关闭校验", ["numbering"], "", "随便问问",
        offline=False, reflex_mode="off") == ("关闭校验", False)


def test_cited_recipe_prefers_main_dish_over_alternative(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    orch = object.__new__(om.Orchestrator)
    monkeypatch.setattr(orch, "_candidates", lambda results: [
        {"id": "a", "name": "小炒黄牛肉"},
        {"id": "b", "name": "水煮牛肉"},
    ])
    monkeypatch.setattr(om, "_resolve_dish_ids", lambda name: [
        {"dish_id": name, "display_name": name, "ingredients": []}
    ])
    citations = [
        Citation(dish_id="b", display_name="水煮牛肉", source_path="b.md"),
        Citation(dish_id="a", display_name="小炒黄牛肉", source_path="a.md"),
    ]
    results = [ToolResult(ok=True, data=[{"dish_id": "a"}, {"dish_id": "b"}])]
    recipe = orch._cited_recipe(
        "先推小炒黄牛肉，想吃麻辣可以备选水煮牛肉。", citations, results)
    assert recipe is not None
    assert recipe["display_name"] == "小炒黄牛肉"


async def test_judge_relax_keeps_hard_constraints(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    verdicts = [
        JudgeVerdict("partial", "filters_too_strict", ["d1"], "relax_filters",
                     0.5, "条件太死", "llm"),
        JudgeVerdict("relevant", "judge_uncertain", ["d1"], "accept",
                     0.7, "可以", "llm"),
    ]
    seen_filters: list[Filters] = []

    async def fake_judge(*args, **kwargs):
        return verdicts.pop(0)

    async def fake_dispatch(intent, query, out, uid, **kwargs):
        seen_filters.append(kwargs["filters"])
        return [ToolResult(ok=True, data=[{"dish_id": "d1"}])], [], None

    orch = object.__new__(om.Orchestrator)
    orch._offline = False
    monkeypatch.setattr(om, "judge", fake_judge)
    monkeypatch.setattr(orch, "_candidates", lambda results: [
        {"id": "d1", "name": "牛肉", "category": ["meat_dish"]}])
    monkeypatch.setattr(orch, "_guard_verdict", lambda verdict, *a, **kw: verdict)
    monkeypatch.setattr(orch, "_keep", lambda results, citations, ids: (results, citations))
    monkeypatch.setattr(orch, "_dispatch", fake_dispatch)

    intent = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                          entities=Entities())
    hard = Filters(include_ingredients=["牛肉"], category=["meat_dish"],
                   max_time_minutes=30, tools=["微波炉"], max_difficulty=2)
    await orch._judge_loop(intent, [ToolResult(ok=True, data=[{"dish_id": "d1"}])],
                           [], None, hard, ChannelPlan(["vector"], "test"), [],
                           uid="u1", query="30分钟内牛肉")
    assert len(seen_filters) == 1
    relaxed = seen_filters[0]
    assert relaxed.max_time_minutes == 30
    assert relaxed.tools == ["微波炉"]
    assert relaxed.include_ingredients == ["牛肉"]
    assert relaxed.category == ["meat_dish"]
    assert relaxed.max_difficulty is None


async def test_sub_judge_rejects_irrelevant(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    orch = object.__new__(om.Orchestrator)
    orch._offline = False
    monkeypatch.setattr(orch, "_candidates",
                        lambda results: [{"id": "d1", "name": "番茄汤",
                                          "category": ["soup"]}])
    monkeypatch.setattr(orch, "_guard_verdict", lambda verdict, *a, **kw: verdict)

    async def fake_judge(query, candidates, **kwargs):
        return JudgeVerdict("irrelevant", "route_wrong", [], "accept", 0.5,
                            "问的是荤菜，召回的是汤", "llm")

    monkeypatch.setattr(om, "judge", fake_judge)
    intent = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                          entities=Entities())
    results = [ToolResult(ok=True, data=[{"dish_id": "d1"}])]
    verdict = await orch._judge_sub(intent, "推荐一道牛肉荤菜",
                                    Filters(category=["meat_dish"]), results, None)
    assert verdict.usable is False
    assert verdict.verdict == "irrelevant"


async def test_sub_retrieve_keeps_only_judged_candidates(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    orch = object.__new__(om.Orchestrator)
    orch._offline = False

    async def fake_dispatch(*args, **kwargs):
        data = [{"dish_id": "d1"}, {"dish_id": "d2"}]
        cits = [Citation(dish_id="d1", display_name="甲", source_path="d1.md"),
                Citation(dish_id="d2", display_name="乙", source_path="d2.md")]
        return [ToolResult(ok=True, data=data, citations=cits)], cits, None

    async def fake_judge_sub(*args, **kwargs):
        return JudgeVerdict("partial", "judge_uncertain", ["d1"], "accept",
                            0.6, "只保留第一道", "llm")

    monkeypatch.setattr(orch, "_dispatch", fake_dispatch)
    monkeypatch.setattr(orch, "_judge_sub", fake_judge_sub)
    intent = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                          entities=Entities())
    results, citations, verdict = await orch._sub_retrieve(
        intent, "配一道汤", Filters(), ChannelPlan(["vector"], "test"), None, "u1", None)
    assert verdict is not None and verdict.usable is True
    assert [r.data[0]["dish_id"] for r in results] == ["d1"]
    assert results[0].trace["sub_question"] == "配一道汤"
    assert [c.dish_id for c in citations] == ["d1"]


def test_amount_check_accepts_duplicate_ingredient_amounts():
    from cookrag.agentic.checks import check_amount_consistency

    recipe = {"ingredients": [
        {"name": "盐", "amount": 3.0},
        {"name": "盐", "amount": 5.0},
        {"name": "鸡腿肉", "amount": 500.0},
    ]}
    assert check_amount_consistency("盐 3g，鸡腿肉 500g", recipe) == (True, "ok")
    assert check_amount_consistency("盐 9g，鸡腿肉 500g", recipe) == (
        False, "amount_mismatch:盐")


def test_amount_check_ignores_next_ingredient_and_accepts_raw_approx():
    from cookrag.agentic.checks import check_amount_consistency

    recipe = {"ingredients": [
        {"name": "生姜", "amount": 10.0, "raw": "- 生姜 10g"},
        {"name": "洋葱", "amount": 1.0, "raw": "- 洋葱 1 个（约 100g）"},
        {"name": "水", "amount": 100.0, "raw": "- 水 100ml"},
    ]}
    # 「生姜、大蒜和水100ml」里的 100ml 不是生姜用量
    assert check_amount_consistency("放生姜、大蒜和水100ml", recipe) == (True, "ok")
    # 洋葱的近似重量 100g 也是合法用量
    assert check_amount_consistency("放洋葱块约100g", recipe) == (True, "ok")
    assert check_amount_consistency("放生姜 99g", recipe) == (False, "amount_mismatch:生姜")


async def test_sub_retrieve_executes_reroute(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    orch = object.__new__(om.Orchestrator)
    orch._offline = False
    dispatch_calls: list[str] = []
    judge_calls: list[int] = []

    async def fake_dispatch(intent, query, out, uid, **kwargs):
        dispatch_calls.append(query)
        did = "d1" if len(dispatch_calls) == 1 else "d2"
        cit = Citation(dish_id=did, display_name=did, source_path=f"{did}.md")
        return [ToolResult(ok=True, data=[{"dish_id": did}], citations=[cit])], [cit], None

    async def fake_judge_sub(*args, **kwargs):
        judge_calls.append(1)
        if len(judge_calls) == 1:
            return JudgeVerdict("partial", "route_wrong", ["d1"], "reroute",
                                0.6, "换一路试试", "llm")
        return JudgeVerdict("relevant", "route_match", ["d2"], "accept",
                            0.9, "换路后命中", "llm")

    monkeypatch.setattr(orch, "_dispatch", fake_dispatch)
    monkeypatch.setattr(orch, "_judge_sub", fake_judge_sub)
    intent = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                          entities=Entities())
    out: list[dict] = []
    results, citations, verdict = await orch._sub_retrieve(
        intent, "配一道汤", Filters(), ChannelPlan(["vector"], "test"), out, "u1", None)
    assert len(dispatch_calls) == 2
    assert [r.data[0]["dish_id"] for r in results] == ["d2"]
    assert [c.dish_id for c in citations] == ["d2"]
    assert verdict.usable is True
    assert any(t["data"]["span"] == "reroute" and t["data"].get("scope") == "sub"
               for t in out)


async def test_sub_retrieve_uses_web_action(monkeypatch):
    import cookrag.orchestrator.orchestrator as om

    orch = object.__new__(om.Orchestrator)
    orch._offline = False

    async def fake_dispatch(*args, **kwargs):
        cit = Citation(dish_id="d1", display_name="甲", source_path="d1.md")
        return [ToolResult(ok=True, data=[{"dish_id": "d1"}], citations=[cit])], [cit], None

    async def fake_judge_sub(*args, **kwargs):
        return JudgeVerdict("irrelevant", "gold_missing", [], "web",
                            0.6, "本地没有", "llm")

    async def fake_call(name, out, **kwargs):
        cit = Citation(dish_id="web", display_name="网页", source_path="https://x",
                       source="web", url="https://x")
        return ToolResult(ok=True, data=[{"title": "微波炉安全", "url": "https://x",
                                          "snippet": "不要加热带壳鸡蛋"}],
                          citations=[cit], trace={"provider": "tavily"})

    class S:
        web_search_enabled = True

    monkeypatch.setattr(orch, "_dispatch", fake_dispatch)
    monkeypatch.setattr(orch, "_judge_sub", fake_judge_sub)
    monkeypatch.setattr(orch, "_call", fake_call)
    monkeypatch.setattr(om, "get_settings", lambda: S())
    intent = IntentResult(type=IntentType.KNOWLEDGE_QUERY, confidence=0.8,
                          entities=Entities())
    out: list[dict] = []
    results, citations, verdict = await orch._sub_retrieve(
        intent, "微波炉怎么安全加热", Filters(), ChannelPlan(["vector"], "test"),
        out, "u1", None)
    assert results and results[0].trace["provider"] == "tavily"
    assert citations[0].source == "web"
    assert verdict.usable is True
    assert any(t["data"]["span"] == "web_search" and t["data"].get("scope") == "sub"
               for t in out)
