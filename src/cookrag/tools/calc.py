"""分量计算工具（规格书 5.4 / T6）：按目标人数等比缩放用料，不编造缺失的基准。"""
from __future__ import annotations

import json
from pathlib import Path

from ..common.models import ToolResult
from ..settings import get_settings
from .registry import Tool


def _load(dish_id: str) -> dict | None:
    path: Path = get_settings().processed_dir / "recipes.jsonl"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if r["dish_id"] == dish_id:
                    return r
            except json.JSONDecodeError:
                continue
    return None


class CalcPortionTool(Tool):
    name = "calc_portion"
    description = "把菜谱用料按目标人数等比缩放；缺少基准人数时给出提示而不编造。"

    async def run(self, dish_id: str, servings: int) -> ToolResult:
        if servings <= 0:
            return ToolResult(ok=False, error_type="E_INPUT", message="人数必须大于 0")
        r = _load(dish_id)
        if r is None:
            return ToolResult(ok=False, error_type="E_NOT_FOUND", message=f"未找到 {dish_id}")
        base = r.get("servings")
        if not base:
            # 铁律：不编造基准。原文没写几份就不能精确缩放，给出定性提示
            scaled = [{"name": i["name"], "amount": i["amount"], "unit": i["unit"]}
                      for i in r["ingredients"]]
            return ToolResult(ok=True, data={
                "servings": servings, "base_servings": None,
                "note": "原文未标注基准人数，无法精确换算；以下为原方用料，请按经验估计。",
                "ingredients": scaled,
            })
        factor = servings / base
        scaled = []
        for i in r["ingredients"]:
            amt = i["amount"]
            new_amt = round(amt * factor, 2) if amt is not None else None
            scaled.append({"name": i["name"], "amount": new_amt, "unit": i["unit"],
                           "group": i.get("group")})
        return ToolResult(ok=True, data={"servings": servings, "base_servings": base,
                                         "factor": round(factor, 3), "ingredients": scaled})
