"""图片理解与三级决策（方案 6.5）。

CLIP 先给候选与置信度，再按档位决定：定论 / 双路校验 / 澄清 / 越界拒答。
VLM 只在需要时调用一次（省成本），失败自动退 CLIP-only。
"""
from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..common.logging import get_logger
from ..settings import get_settings
from .encoder import get_encoder

log = get_logger("vision.understand")

PROMPT_VERSION = "vis-v1"

_VLM_SYS = ("你是菜品识别助手。只根据图片内容判断，认不出就承认，不要编造。严格输出 JSON。")
_VLM_USER = (
    "看这张图回答：\n"
    "1) 是不是菜品照片（有人物、证件、风景就写 false）；\n"
    "2) 最可能的菜名（可多给，按可能性排序）；\n"
    "3) 看得到的主要食材（用常见中文名，如「鸡蛋」「番茄」）；\n"
    "4) 能看出的做法特征。\n"
    '只输出 JSON：{"is_food":true,"dish_candidates":["..."],"ingredients":["..."],'
    '"cooking_clues":["..."],"confidence":0.0,"refusal_reason":""}'
)


@dataclass
class VisionResult:
    dish_candidates: list[dict] = field(default_factory=list)   # [{dish_id,name,score,image_path}]
    ingredients: list[str] = field(default_factory=list)        # 归一后的食材
    is_food: bool = True
    confidence: float = 0.0
    method: str = "none"                                        # clip | vlm | hybrid | none
    tier: str = "low"                                           # high | mid | low | off_scope
    notes: list[str] = field(default_factory=list)
    vlm: dict = field(default_factory=dict)

    def to_trace(self) -> dict:
        return {"method": self.method, "tier": self.tier,
                "confidence": round(self.confidence, 3),
                "is_food": self.is_food,
                "candidates": [{"dish_id": c.get("dish_id"), "name": c.get("name"),
                                "score": round(float(c.get("score") or 0), 3)}
                               for c in self.dish_candidates[:5]],
                "ingredients": self.ingredients,
                "notes": self.notes}


def _cfg() -> dict[str, Any]:
    return get_settings().vision_cfg.get("vision", {})


def _dish_names() -> dict[str, str]:
    from ..tools.recipe import _load_recipes

    return {did: (r.get("display_name") or r.get("name") or did)
            for did, r in _load_recipes().items()}


def _norm_ingredients(items: list[str]) -> list[str]:
    from ..graph.normalize import norm
    from ..retrieval.graph_store import get_graph_store

    try:
        vocab = get_graph_store(get_settings()).vocabulary()
    except Exception:  # noqa: BLE001
        vocab = {}
    out: list[str] = []
    for it in items:
        if not it:
            continue
        n = norm(str(it))
        if n in vocab or str(it) in vocab:
            if n not in out:
                out.append(n)
        elif n and n not in out:
            out.append(n)
    return out[:8]


def _clip_candidates(path: str, top_k: int,
                     exclude_image_ids: set[str] | None = None) -> tuple[list[dict], list[str]]:
    enc = get_encoder()
    if not enc.available:
        return [], ["CLIP 权重缺失，视觉检索未启用"]
    from .indexer import ImageVectorStore

    vec = enc.encode_image(path)
    # 先按菜聚合（同菜多图取加权分），避免前 5 张全是同一道菜
    grouped = ImageVectorStore().search_dishes(vec, top_k=top_k,
                                               exclude_image_ids=exclude_image_ids)
    names = _dish_names()
    cands = []
    for g in grouped:
        did, name = _resolve_dish(g["dish_id"], names)
        cands.append({"dish_id": did, "name": name,
                      "score": float(g["score"]), "image_path": g.get("path")})
    return cands, []


def _resolve_dish(dish_id: str, names: dict[str, str]) -> tuple[str, str]:
    """图库里的 dish_id 是「品类/菜目录」，菜谱里的 key 是「品类/菜目录/菜名」。

    早期直接用图库 id 去查菜名表，查不到就退回原串，前端于是显示
    「aquatic/蛏抱蛋」，而下游按菜名匹配也很难命中。这里统一收敛到菜谱的 key。
    """
    if dish_id in names:
        return dish_id, names[dish_id]
    for key, disp in names.items():
        if key.startswith(dish_id + "/") or dish_id.startswith(key + "/"):
            return key, disp
    return dish_id, dish_id.rsplit("/", 1)[-1]


async def _vlm_look(path: str) -> dict:
    from ..llm.client import get_llm

    cfg = _cfg()
    if not cfg.get("send_image_to_vlm", True):
        return {}
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    llm = get_llm()
    for prompt in (_VLM_USER, "这是什么菜？只输出 JSON：{\"is_food\":true,\"dish_candidates\":[],"
                              "\"ingredients\":[],\"confidence\":0.0}"):
        try:
            raw = await llm.generate_mm(_VLM_SYS, prompt, image_b64=b64, mime=mime, fast=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("vlm_failed", error=str(exc)[:120])
            return {}
        i = raw.find("{")
        if i >= 0:
            try:
                return json.loads(raw[i:raw.rfind("}") + 1])
            except json.JSONDecodeError:
                continue
    return {}


def match_dish_names(names: list[str]) -> list[dict]:
    """把 VLM 给的菜名映射到库内 dish_id（精确名优先，其次包含匹配）。"""
    if not names:
        return []
    table = _dish_names()
    out: list[dict] = []
    for n in names:
        n = str(n).strip()
        if not n:
            continue
        for did, disp in table.items():
            if n == disp:
                out.append({"dish_id": did, "name": disp, "score": 1.0})
                break
        else:
            for did, disp in table.items():
                if n in disp or disp in n:
                    out.append({"dish_id": did, "name": disp, "score": 0.6})
                    break
    return out


async def understand_image(path: str, top_k: int | None = None,
                           exclude_image_ids: set[str] | None = None) -> VisionResult:
    cfg = _cfg()
    k = int(top_k or cfg.get("top_k", 5))
    high = float(cfg.get("confidence_high", 0.86))
    mid = float(cfg.get("confidence_mid", 0.70))
    margin_req = float(cfg.get("margin", 0.04))

    res = VisionResult()
    cands, notes = _clip_candidates(path, k, exclude_image_ids=exclude_image_ids)
    res.notes.extend(notes)
    res.dish_candidates = cands
    if not cands:
        res.method = "none"
        res.tier = "low"
        res.confidence = 0.0
        return res

    top1 = cands[0]["score"]
    margin = top1 - (cands[1]["score"] if len(cands) > 1 else 0.0)
    res.confidence = top1
    res.method = "clip"

    if top1 >= high and margin >= margin_req:
        res.tier = "high"
        return res

    # 中/低档：请 VLM 看一眼，双路一致才定论
    vlm = await _vlm_look(path)
    if vlm:
        res.vlm = vlm
        res.method = "hybrid"
        res.is_food = bool(vlm.get("is_food", True))
        if not res.is_food:
            res.tier = "off_scope"
            res.notes.append(str(vlm.get("refusal_reason") or "图里不是菜品"))
            return res
        res.ingredients = _norm_ingredients(list(vlm.get("ingredients") or []))
        named = match_dish_names([str(x) for x in (vlm.get("dish_candidates") or [])])
        if named:
            agree = any(n["dish_id"] == cands[0]["dish_id"] for n in named[:2])
            if agree or top1 >= mid:
                merged: dict[str, dict] = {}
                for c in named[:3]:
                    merged[c["dish_id"]] = {**c, "image_path": cands[0].get("image_path")}
                for c in cands[:3]:
                    merged.setdefault(c["dish_id"], c)
                res.dish_candidates = list(merged.values())[:3]
                res.tier = "high" if agree else "mid"
                res.confidence = max(top1, float(vlm.get("confidence") or 0))
                return res
        res.tier = "mid" if top1 >= mid else "low"
        return res

    res.tier = "mid" if top1 >= mid else "low"
    res.notes.append("VLM 不可用，只用 CLIP 判断")
    return res