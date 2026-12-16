"""视觉工具（方案 6.6）：把图片识别的结果合成现有意图，不另开一套问答。

`vision_to_intent()` 是唯一出口：
- 认出菜名 → recipe_detail + dish_name（与手打菜名同一条链，图通道 off）
- 认出食材 → recipe_recommend + ingredients（图通道 local，做约束求解）
- 认不准 → unclear，交给编排器走澄清话术
"""
from __future__ import annotations

from ..common.logging import get_logger
from ..common.models import Entities, IntentResult, IntentType
from ..vision.understand import VisionResult

log = get_logger("tools.vision")


def vision_to_intent(vr: VisionResult, text: str = "") -> IntentResult:
    """图片识别 → 意图。text 是用户附带的文字约束（「少油」「两个人」）。"""
    notes = list(vr.notes)

    if vr.tier == "off_scope" or not vr.is_food:
        return IntentResult(type=IntentType.OUT_OF_SCOPE, confidence=0.9, source="rule",
                            verify_chain=[{"span": "vision", "tier": vr.tier}] +
                                         [{"span": "note", "text": n} for n in notes])

    cands = [c for c in vr.dish_candidates if c.get("dish_id")]
    if vr.tier == "high" and cands:
        top = cands[0]
        return IntentResult(
            type=IntentType.RECIPE_DETAIL, confidence=round(float(vr.confidence), 3),
            entities=Entities(dish_name=top["name"],
                              ingredients=list(vr.ingredients)),
            source="rule", verify_chain=[{"span": "vision", "tier": vr.tier,
                                          "dish": top["name"]}])

    if vr.ingredients:
        # 认出食材：走推荐 + 图约束（叠加用户画像忌口由编排器完成）
        return IntentResult(
            type=IntentType.RECIPE_RECOMMEND, confidence=round(float(vr.confidence), 3),
            entities=Entities(ingredients=list(vr.ingredients)),
            source="rule", verify_chain=[{"span": "vision", "tier": vr.tier,
                                          "ingredients": vr.ingredients}])

    if vr.tier == "mid" and len(cands) >= 2:
        from ..common.models import ClarifyOption
        return IntentResult(
            type=IntentType.RECIPE_DETAIL, confidence=round(float(vr.confidence), 3),
            entities=Entities(dish_name=None), source="rule", unclear=True,
            clarify_question="可能是下面这几道之一，你点一个？",
            clarify_options=[ClarifyOption(label=c["name"], value=c["name"])
                             for c in cands[:3]],
            verify_chain=[{"span": "vision", "tier": vr.tier}])

    from ..common.models import ClarifyOption
    return IntentResult(
        type=IntentType.RECIPE_RECOMMEND, confidence=round(float(vr.confidence), 3),
        entities=Entities(), source="rule", unclear=True,
        clarify_question="这张图我认不准，能说下是什么菜，或者用了哪些食材吗？",
        clarify_options=[ClarifyOption(label="我说菜名", value="这道菜叫什么来着…"),
                         ClarifyOption(label="我说食材", value="图里主要有…")],
        verify_chain=([{"span": "vision", "tier": vr.tier}]
                      + [{"span": "note", "text": n} for n in notes]))


def vision_prompt_text(vr: VisionResult, text: str = "") -> str:
    """给答案生成的一行「我看到什么」，让回答有据可依且不夸大。"""
    bits: list[str] = []
    if vr.ingredients:
        bits.append("图里看到：" + "、".join(vr.ingredients))
    if vr.dish_candidates:
        bits.append("最像：" + "、".join(c["name"] for c in vr.dish_candidates[:2]))
    if vr.confidence:
        bits.append(f"置信度 {vr.confidence:.2f}")
    if text.strip():
        bits.append(f"用户补充：{text.strip()}")
    return "；".join(bits)
