"""生成 golden_vision.jsonl（方案 8.1）：留一图识别 + 食材标注（代理标签）。

说明：语料里只有菜品图，没有「非菜品」负样本，所以 is_food 只有正例；
负样本一项在报告里标注为「未测」，不伪造数据。
用法：python scripts/build_eval_vision.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.settings import REPO_ROOT  # noqa: E402

OUT = ROOT / "data" / "eval" / "golden_vision.jsonl"
IMAGES = ROOT / "data" / "processed" / "images.jsonl"
RECIPES = ROOT / "data" / "processed" / "recipes.jsonl"


def load_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def main() -> None:
    imgs = load_jsonl(IMAGES)
    recipes = {r["dish_id"]: r for r in load_jsonl(RECIPES)}
    by_dish: dict[str, list[dict]] = defaultdict(list)
    for r in imgs:
        by_dish[r["dish_id"]].append(r)

    cases: list[dict] = []
    skipped_single = 0
    for dish, rows in sorted(by_dish.items()):
        # 留一图要求该菜至少 2 张：只有 1 张时把图剔掉就无正解，算进来等于给自己扣分
        if len(rows) < 2:
            skipped_single += 1
            continue
        finished = [r for r in rows if r["kind"] == "finished"] or rows
        q = finished[0]
        rec = recipes.get(dish) or {}
        gold_ings = [i.get("name") for i in (rec.get("ingredients") or [])
                     if i.get("name")][:6]
        cases.append({"image_id": q["image_id"], "rel_path": q["rel_path"],
                      "split": "query", "gold_dish": dish,
                      "gold_ingredients": gold_ings,
                      "gold_ingredients_proxy": True,
                      "is_food": True})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases),
                   encoding="utf-8")
    print(f"写出 {len(cases)} 条识别样本（覆盖 {len(by_dish)} 道菜；"
          f"单图菜 {skipped_single} 道不计入留一图）→ {OUT}")
    print(f"图库覆盖率：{len(by_dish)}/{len(recipes)} 道有图")


if __name__ == "__main__":
    main()