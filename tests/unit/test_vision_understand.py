"""视觉理解降级口径：VLM 失败 / 关闭要能被上层区分，不能都写成「不可用」。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from cookrag.settings import get_settings
from cookrag.vision import understand

pytestmark = pytest.mark.skipif(
    not (get_settings().processed_dir / "recipes.jsonl").exists(),
    reason="VLM 候选校验依赖本地 recipes.jsonl；CI 干净检出跳过")


def _cfg(**kw) -> SimpleNamespace:
    base = {"confidence_high": 0.92, "confidence_mid": 0.84, "margin": 0.05,
            "top_k": 5, "send_image_to_vlm": True}
    base.update(kw)
    return SimpleNamespace(vision_cfg={"vision": base})


def _cands() -> list[dict]:
    return [{"dish_id": "aquatic/清蒸鲈鱼/清蒸鲈鱼", "name": "清蒸鲈鱼",
             "score": 0.81, "image_path": "x.jpg"},
            {"dish_id": "aquatic/糖醋鲤鱼/糖醋鲤鱼", "name": "糖醋鲤鱼",
             "score": 0.79, "image_path": "y.jpg"}]


@pytest.mark.asyncio
async def test_vlm_failure_is_marked(monkeypatch) -> None:
    monkeypatch.setattr(understand, "get_settings", lambda: _cfg())
    monkeypatch.setattr(understand, "_clip_candidates",
                        lambda *a, **kw: (_cands(), []))

    async def _fail(_path: str) -> dict:
        return {}

    monkeypatch.setattr(understand, "_vlm_look", _fail)
    r = await understand.understand_image("x.jpg")
    assert r.vlm_failed is True
    assert r.method == "clip"
    assert any("VLM 调用失败" in n for n in r.notes)
    assert r.to_trace()["vlm_failed"] is True


@pytest.mark.asyncio
async def test_vlm_disabled_is_not_reported_as_failure(monkeypatch) -> None:
    monkeypatch.setattr(understand, "get_settings",
                        lambda: _cfg(send_image_to_vlm=False))
    monkeypatch.setattr(understand, "_clip_candidates",
                        lambda *a, **kw: (_cands(), []))
    r = await understand.understand_image("x.jpg")
    assert r.vlm_failed is False
    assert any("VLM 已关闭" in n for n in r.notes)


def _vlm(dish: str, *, is_food: bool = True, confidence: float = 0.7) -> dict:
    return {"is_food": is_food, "dish_candidates": [dish],
            "ingredients": ["鱼"], "confidence": confidence}


@pytest.mark.asyncio
async def test_vlm_agreement_keeps_clip_order_and_locks_high(monkeypatch) -> None:
    monkeypatch.setattr(understand, "get_settings", lambda: _cfg())
    monkeypatch.setattr(understand, "_clip_candidates",
                        lambda *a, **kw: (_cands(), []))

    async def _look(_p: str) -> dict:
        return _vlm("清蒸鲈鱼")

    monkeypatch.setattr(understand, "_vlm_look", _look)
    r = await understand.understand_image("x.jpg")
    assert r.tier == "high"
    assert r.dish_candidates[0]["dish_id"] == "aquatic/清蒸鲈鱼/清蒸鲈鱼"


@pytest.mark.asyncio
async def test_vlm_disagreement_does_not_override_confident_clip(monkeypatch) -> None:
    """两路不一致且 CLIP 分不低：保住 CLIP 首选，只降级到 mid 请用户确认。"""
    monkeypatch.setattr(understand, "get_settings", lambda: _cfg())
    cands = _cands()
    cands[0]["score"] = 0.88
    cands[1]["score"] = 0.80
    monkeypatch.setattr(understand, "_clip_candidates", lambda *a, **kw: (cands, []))

    async def _look(_p: str) -> dict:
        return _vlm("糖醋鲤鱼")

    monkeypatch.setattr(understand, "_vlm_look", _look)
    r = await understand.understand_image("x.jpg")
    assert r.tier == "mid"
    assert r.dish_candidates[0]["dish_id"] == "aquatic/清蒸鲈鱼/清蒸鲈鱼"


@pytest.mark.asyncio
async def test_vlm_rescues_when_clip_is_low_but_stays_mid(monkeypatch) -> None:
    """CLIP 很低置信、VLM 能对上库内菜名：用 VLM 候选，但不敢定到 high。"""
    monkeypatch.setattr(understand, "get_settings", lambda: _cfg())
    monkeypatch.setattr(understand, "_clip_candidates",
                        lambda *a, **kw: (_cands(), []))

    async def _look(_p: str) -> dict:
        return _vlm("糖醋鲤鱼")

    monkeypatch.setattr(understand, "_vlm_look", _look)
    r = await understand.understand_image("x.jpg")
    assert r.tier == "mid"
    assert r.dish_candidates[0]["dish_id"] == "aquatic/糖醋鲤鱼/糖醋鲤鱼"


@pytest.mark.asyncio
async def test_low_confidence_not_food_is_not_off_scope(monkeypatch) -> None:
    """低置信的「不是菜品」不能直接拒答（蛋糕过程图曾被误拒）。"""
    monkeypatch.setattr(understand, "get_settings", lambda: _cfg())
    monkeypatch.setattr(understand, "_clip_candidates",
                        lambda *a, **kw: (_cands(), []))

    async def _look(_p: str) -> dict:
        return {"is_food": False, "dish_candidates": [], "confidence": 0.35,
                "refusal_reason": "过程图"}

    monkeypatch.setattr(understand, "_vlm_look", _look)
    r = await understand.understand_image("x.jpg")
    assert r.tier != "off_scope"
    assert r.is_food is True
    assert r.dish_candidates
