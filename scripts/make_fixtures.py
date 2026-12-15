"""从语料生成测试夹具（规格 19.1）：抽 10 篇覆盖五类块，冻结 sha256。"""
from __future__ import annotations

import hashlib
import json
import random

from cookrag.settings import get_settings

SEED = 20261212


def main() -> int:
    s = get_settings()
    fixtures = s.fixtures_dir
    fixtures.mkdir(parents=True, exist_ok=True)
    recipes_path = s.processed_dir / "recipes.jsonl"
    rows = [json.loads(line) for line in
            recipes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(SEED)
    # 覆盖不同 category 与块类型
    cats = ["meat_dish", "vegetable_dish", "soup", "staple", "dessert",
            "breakfast", "drink", "condiment", "aquatic", "semi-finished"]
    picked: list[dict] = []
    for cat in cats:
        pool = [r for r in rows if cat in r.get("category", [])]
        if pool:
            picked.append(rng.choice(pool))
    manifest = {"files": []}
    for r in picked:
        src = s.raw_dir / r["source_path"]
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8-sig")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out = fixtures / (r["dish_id"].replace("/", "__") + ".md")
        out.write_text(text, encoding="utf-8")
        manifest["files"].append({"dish_id": r["dish_id"], "file": out.name, "sha256": sha})
    (fixtures / "fixtures_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(manifest['files'])} fixtures to {fixtures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
