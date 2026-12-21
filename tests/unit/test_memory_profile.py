"""口味画像的写入语义：条目级证据、计数、状态机、候选口径。

回归背景：跨会话沉淀一次写多条候选时，所有卡片共用第一条的 evidence；
每点一次「再猜一次」又给全批 +1 hits、+0.05 置信度，于是「出现 3 次 / 把握 95%」
反映的是按钮点了几次，不是用户说过几次。
"""
from __future__ import annotations

import time

import pytest

from cookrag.memory.candidate import (
    blocked_by_mute,
    clean_evidence,
    evidence_supported,
    valid_candidate,
)
from cookrag.memory.consolidate import _pick_candidates
from cookrag.memory.profile import ProfileStore, pending_notes, profile_prompt


@pytest.fixture()
def store() -> ProfileStore:
    s = ProfileStore()
    s._pg_degraded = True  # 强制内存分支，单测不连 PG
    return s


async def test_evidence_is_stored_per_item(store: ProfileStore) -> None:
    await store.upsert_items("u1", [
        {"kind": "like", "value": "牛肉", "confidence": 0.8, "evidence": "我今天想吃牛肉"},
        {"kind": "like", "value": "鸭子", "confidence": 0.6, "evidence": "我想吃鸭子，要怎么做"},
    ], source="consolidate", origin="inferred", status="pending")

    rows = {r["value"]: r for r in await store.list_items("u1")}
    assert rows["牛肉"]["evidence"] == "我今天想吃牛肉"
    assert rows["鸭子"]["evidence"] == "我想吃鸭子，要怎么做"


async def test_same_evidence_does_not_inflate_hits_or_confidence(store: ProfileStore) -> None:
    item = {"kind": "like", "value": "牛肉", "confidence": 0.8, "evidence": "我今天想吃牛肉"}
    for _ in range(3):
        await store.upsert_items("u1", [item], origin="inferred", status="pending")

    [row] = await store.list_items("u1")
    assert row["hits"] == 1
    assert row["confidence"] == pytest.approx(0.8)


async def test_new_evidence_counts_once(store: ProfileStore) -> None:
    base = {"kind": "like", "value": "牛肉", "confidence": 0.8, "evidence": "我今天想吃牛肉"}
    await store.upsert_items("u1", [base], origin="inferred", status="pending")
    await store.upsert_items("u1", [{**base, "evidence": "牛肉一次多买点"}],
                             origin="inferred", status="pending")

    [row] = await store.list_items("u1")
    assert row["hits"] == 2
    assert row["confidence"] == pytest.approx(0.85)


async def test_per_item_status_allergy_active_like_pending(store: ProfileStore) -> None:
    await store.upsert_items("u1", [
        {"kind": "allergy", "value": "花生", "evidence": "我对花生过敏", "status": "active"},
        {"kind": "like", "value": "牛肉", "evidence": "我今天想吃牛肉", "status": "pending"},
    ], origin="inferred", status="pending")

    rows = {r["value"]: r for r in await store.list_items("u1")}
    assert rows["花生"]["status"] == "active"
    assert rows["牛肉"]["status"] == "pending"


async def test_pending_allergy_promotes_to_active(store: ProfileStore) -> None:
    item = {"kind": "allergy", "value": "花生", "evidence": "我对花生过敏", "status": "pending"}
    await store.upsert_items("u1", [item], origin="inferred", status="pending")
    await store.upsert_items("u1", [{**item, "status": "active"}],
                             origin="inferred", status="pending")

    [row] = await store.list_items("u1")
    assert row["status"] == "active"


async def test_decide_reject_is_kept_but_not_pending(store: ProfileStore) -> None:
    written = await store.upsert_items(
        "u1", [{"kind": "like", "value": "牛肉", "evidence": "我今天想吃牛肉"}],
        origin="inferred", status="pending")
    row = await store.decide("u1", written[0]["id"], "reject")
    assert row is not None and row["status"] == "rejected"


@pytest.mark.parametrize("kind,value", [
    ("diet", "微波炉做菜"), ("diet", "电饭煲简餐"), ("diet", "三菜一汤"), ("diet", "清爽开胃"),
    ("like", "怎么做牛肉"), ("diet", "随便"),
])
def test_rejects_non_preference_values(kind: str, value: str) -> None:
    assert not valid_candidate(kind, value)


@pytest.mark.parametrize("kind,value", [
    ("like", "牛肉"), ("like", "鸭子"), ("like", "涮牛肉"), ("diet", "清淡"),
    ("diet", "低盐"), ("diet", "减脂"), ("cuisine", "川菜"), ("allergy", "花生"),
])
def test_accepts_real_preference_values(kind: str, value: str) -> None:
    assert valid_candidate(kind, value)


def test_clean_evidence_strips_quotes() -> None:
    assert clean_evidence("「我今天想吃牛肉」") == "我今天想吃牛肉"
    assert clean_evidence("  ") == ""


def test_evidence_must_come_from_dialogue() -> None:
    dialogue = "- 我今天想吃牛肉\n- 我想吃鸭子，要怎么做"
    assert evidence_supported("我今天想吃牛肉", dialogue)
    assert evidence_supported("我今天想吃牛肉。", dialogue)
    assert not evidence_supported("我从小就爱吃牛肉", dialogue)


def test_pick_candidates_filters_and_keeps_own_evidence() -> None:
    dialogue = "- 我今天想吃牛肉\n- 太辣的不行\n- 我对花生过敏"
    data = [
        {"kind": "like", "value": "牛肉", "confidence": 0.5, "evidence": "我今天想吃牛肉"},
        {"kind": "diet", "value": "微波炉做菜", "confidence": 0.7, "evidence": "我今天想吃牛肉"},
        {"kind": "dislike", "value": "辣", "confidence": 0.4, "evidence": "太辣的不行"},
        {"kind": "like", "value": "羊肉", "confidence": 0.4, "evidence": "我昨天吃了羊肉"},
        {"kind": "allergy", "value": "花生", "confidence": 0.6, "evidence": "我对花生过敏"},
    ]
    # 辣 已被用户叫停：不许原地复活
    known = {"辣": {"norm": "辣", "status": "muted"}}

    picked = _pick_candidates(data, known, set(), dialogue)

    assert [p["value"] for p in picked] == ["牛肉", "花生"]
    assert picked[0]["evidence"] == "我今天想吃牛肉"
    assert picked[0]["status"] == "pending"
    assert picked[1]["status"] == "active"  # 过敏越级生效


def test_pick_candidates_skips_manual_norms() -> None:
    dialogue = "- 我今天想吃牛肉"
    data = [{"kind": "like", "value": "牛肉", "confidence": 0.5, "evidence": "我今天想吃牛肉"}]
    assert _pick_candidates(data, {}, {"牛肉"}, dialogue) == []


# ---------- 才不是 vs 别再提（方案 A） ----------

def test_blocked_by_mute_matches_whole_word_inside_value() -> None:
    assert blocked_by_mute("香菜", ["香菜"])
    assert blocked_by_mute("香菜拌牛肉", ["香菜"])
    assert not blocked_by_mute("牛肉", ["香菜"])
    assert not blocked_by_mute("", ["香菜"])


def test_pick_candidates_drops_muted_terms() -> None:
    dialogue = "- 我最近想吃香菜拌牛肉"
    data = [{"kind": "like", "value": "香菜", "confidence": 0.5,
             "evidence": "我最近想吃香菜拌牛肉"}]
    assert _pick_candidates(data, {}, set(), dialogue, ["香菜"]) == []
    assert _pick_candidates(data, {}, set(), dialogue, []) != []


async def test_muted_terms_projection(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "dislike", "value": "香菜", "evidence": "我不吃香菜"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "mute")

    assert await store.muted_terms("u1") == ["香菜"]


async def test_mute_is_permanent_even_with_new_evidence(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "dislike", "value": "香菜", "evidence": "我不吃香菜"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "mute")

    await store.upsert_items(
        "u1", [{"kind": "dislike", "value": "香菜", "confidence": 0.9,
                "evidence": "香菜那个味真受不了"}],
        origin="inferred", status="pending")

    [after] = await store.list_items("u1")
    assert after["status"] == "muted"


async def test_reject_revives_on_new_evidence(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "牛肉", "evidence": "我今天想吃牛肉"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "reject")

    await store.upsert_items(
        "u1", [{"kind": "like", "value": "牛肉", "confidence": 0.8,
                "evidence": "牛肉真香，每周都吃"}],
        origin="inferred", status="pending")

    [after] = await store.list_items("u1")
    assert after["status"] == "pending"
    assert after["confidence"] == pytest.approx(0.6)
    assert after["hits"] == 1


async def test_reject_does_not_revive_on_same_evidence(store: ProfileStore) -> None:
    item = {"kind": "like", "value": "牛肉", "evidence": "我今天想吃牛肉"}
    await store.upsert_items("u1", [item], origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "reject")

    await store.upsert_items("u1", [item], origin="inferred", status="pending")

    [after] = await store.list_items("u1")
    assert after["status"] == "rejected"


async def test_decide_revive_returns_to_pending(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "牛肉", "evidence": "我今天想吃牛肉"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "accept")
    await store.decide("u1", row["id"], "revive")

    [after] = await store.list_items("u1")
    assert after["status"] == "pending"


async def test_rejected_evidence_does_not_boost_other_candidates(store: ProfileStore) -> None:
    # 鸭子 先有自己的证据
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭子", "confidence": 0.6,
                "evidence": "以前常做鸭子"}],
        origin="inferred", status="pending")
    # 同一句「我想吃鸭子，要怎么做」先猜出 鸭肉，再被用户否掉
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭肉", "confidence": 0.6,
                "evidence": "我想吃鸭子，要怎么做"}],
        origin="inferred", status="pending")
    rows = {r["value"]: r for r in await store.list_items("u1")}
    await store.decide("u1", rows["鸭肉"]["id"], "reject")

    # 同一句再给 鸭子 计一次：这句话已被用来否掉别的候选，不该加分
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭子", "confidence": 0.8,
                "evidence": "我想吃鸭子，要怎么做"}],
        origin="inferred", status="pending")

    after = {r["value"]: r for r in await store.list_items("u1")}["鸭子"]
    assert after["hits"] == 1
    assert after["confidence"] == pytest.approx(0.6)
    assert after["evidence"] == "以前常做鸭子"


# ---------- 别再提：有期限、避开推荐、不污染提示词 ----------

async def test_mute_sets_expiry_and_expires_back_to_pending(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭肉", "evidence": "我想吃鸭子，要怎么做"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    muted = await store.decide("u1", row["id"], "mute")
    assert muted is not None
    assert muted["status"] == "muted"
    assert muted["muted_until"] is not None
    assert await store.muted_terms("u1") == ["鸭肉"]

    # 手工让它过期，模拟 90 天之后
    for r in store._mem["u1"]:
        r["muted_until"] = time.time() - 1

    assert await store.expire_mutes("u1") == 1
    [after] = await store.list_items("u1")
    assert after["status"] == "pending"
    assert await store.muted_terms("u1") == []


def test_rejected_and_muted_are_silent_in_prompt() -> None:
    items = [
        {"kind": "dislike", "value": "香菜", "origin": "inferred", "status": "rejected"},
        {"kind": "dislike", "value": "花生", "origin": "inferred", "status": "muted"},
        {"kind": "like", "value": "鸭肉", "origin": "inferred", "status": "muted"},
        {"kind": "diet", "value": "减脂", "origin": "inferred", "status": "pending"},
    ]
    text = profile_prompt(items)
    assert "香菜" not in text
    assert "花生" not in text
    assert "鸭肉" not in text
    assert "减脂" in text  # 未表态的软参考仍保留
    assert pending_notes(items) == []


def test_spin_split_exclusions_uses_status() -> None:
    from cookrag.meal.spin import _split_exclusions

    items = [
        {"kind": "allergy", "value": "花生", "status": "active"},
        {"kind": "dislike", "value": "香菜", "status": "active", "origin": "manual"},
        {"kind": "dislike", "value": "葱", "status": "pending"},
        {"kind": "like", "value": "鸭肉", "status": "muted", "muted_until": None},
        {"kind": "like", "value": "羊肉", "status": "muted",
         "muted_until": "2000-01-01T00:00:00+00:00"},
    ]
    hard, muted = _split_exclusions(items)
    assert hard == ["花生", "香菜"]
    assert muted == ["鸭肉"]  # 过期的叫停不算


def test_spin_drop_terms_matches_name_or_ingredients() -> None:
    from cookrag.meal.spin import _drop_terms

    pool = [
        {"name": "啤酒鸭", "ingredients": [{"name": "鸭肉"}]},
        {"name": "湘祁米夫鸭", "ingredients": [{"name": "鸭子"}]},
        {"name": "番茄炒蛋", "ingredients": [{"name": "鸡蛋"}]},
    ]
    kept = _drop_terms(pool, ["鸭肉"])
    assert [r["name"] for r in kept] == ["番茄炒蛋"]


def test_mute_variants_cover_duck_names() -> None:
    from cookrag.memory.candidate import mute_variants, muted_match

    assert "鸭子" in mute_variants("鸭肉")
    assert muted_match("啤酒鸭", "啤酒鸭 鸭肉 啤酒", ["鸭肉"])
    assert muted_match("湘祁米夫鸭", "湘祁米夫鸭 鸭子 糯米粉", ["鸭肉"])
    assert muted_match("水煮鱼", "水煮鱼 草鱼", ["鱼肉"])
    # 「X」不在词尾的不能误伤：鱼香肉丝 / 牛油果
    assert not muted_match("鱼香肉丝", "鱼香肉丝 猪肉", ["鱼肉"])
    assert not muted_match("牛油果沙拉", "牛油果沙拉 牛油果", ["牛肉"])
    assert not muted_match("番茄炒蛋", "番茄炒蛋 鸡蛋", ["鸭肉"])


def test_muted_exclusion_only_for_open_recommendation() -> None:
    from cookrag.common.models import Entities, Filters, IntentResult, IntentType
    from cookrag.orchestrator.orchestrator import _muted_for_recommend

    items = [{"kind": "like", "value": "鸭肉", "norm": "鸭肉",
              "status": "muted", "muted_until": None}]
    open_reco = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8)
    assert _muted_for_recommend(open_reco, Filters(), items) == ["鸭肉", "鸭子"]
    # 用户自己这轮就点名要它：显式请求，不叫停
    assert _muted_for_recommend(open_reco, Filters(), items, "我想吃鸭肉，推荐什么") == []

    named = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8,
                         entities=Entities(dish_name="啤酒鸭"))
    assert _muted_for_recommend(named, Filters(), items) == []

    by_ingredient = IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.8)
    assert _muted_for_recommend(by_ingredient, Filters(include_ingredients=["鸭肉"]),
                                items) == []

    meal = IntentResult(type=IntentType.MEAL_PLAN, confidence=0.8)
    assert _muted_for_recommend(meal, Filters(), items) == ["鸭肉", "鸭子"]
    meal_named = IntentResult(type=IntentType.MEAL_PLAN, confidence=0.8,
                              entities=Entities(dish_name="啤酒鸭"))
    assert _muted_for_recommend(meal_named, Filters(), items) == []


# ---------- 解禁确认卡：只计数、不自动恢复 ----------

async def test_note_muted_mentions_counts_and_suggests(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭肉", "evidence": "我想吃鸭子，要怎么做"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    await store.decide("u1", row["id"], "mute")

    assert await store.note_muted_mentions("u1", "今天想吃鸭肉火锅") == []
    hits = await store.note_muted_mentions("u1", "鸭肉怎么做才不腥")
    assert [h["id"] for h in hits] == [row["id"]]
    # 说「别再提鸭肉」本身是一次指令，不算「又想吃了」
    assert await store.note_muted_mentions("u1", "别再提鸭肉") == []
    [after] = await store.list_items("u1")
    assert after["status"] == "muted"
    assert after["mute_hits"] == 2


async def test_unban_revive_actions(store: ProfileStore) -> None:
    await store.upsert_items(
        "u1", [{"kind": "like", "value": "鸭肉", "evidence": "我想吃鸭子，要怎么做"}],
        origin="inferred", status="pending")
    [row] = await store.list_items("u1")
    muted = await store.decide("u1", row["id"], "mute")
    assert muted["mute_hits"] == 0

    # 只是这次想吃：继续叫停，到期时间不变
    kept = await store.decide("u1", row["id"], "dismiss_unban")
    assert kept["status"] == "muted"
    assert kept["muted_until"] == muted["muted_until"]

    # 继续叫停：顺延 90 天
    extended = await store.decide("u1", row["id"], "keep_mute")
    assert extended["status"] == "muted"
    assert float(extended["muted_until"]) > float(muted["muted_until"])

    # 解除并记住：变成采信的喜欢
    unbanned = await store.decide("u1", row["id"], "unban")
    assert unbanned["status"] == "active"
    assert unbanned["muted_until"] is None


def test_agent_tool_args_merges_avoid_terms() -> None:
    from cookrag.agentic.tool_agent import _tool_args

    with_avoid = _tool_args("search_recipes", {}, "u1", "今晚吃什么", ["鸭肉"])
    assert "鸭肉" in with_avoid["filters"].exclude_ingredients
    plain = _tool_args("search_recipes", {}, "u1", "今晚吃什么")
    assert "鸭肉" not in plain["filters"].exclude_ingredients
