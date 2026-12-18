"""为已解析语料生成派生元数据审计侧车，并打印覆盖率。

用法：
    python scripts/enrich_metadata.py

输出：
    data/processed/metadata_provenance.jsonl

不改动 `recipes.jsonl` 的原文事实；派生值只记录抽取依据，便于回答与排查时
区分「原文写了什么」和「规则从原文推出来的标签」。
"""
from __future__ import annotations

import json
from collections import Counter

from cookrag.ingest.enrich import derive_all
from cookrag.ingest.parser import _parse_title, _split_sections
from cookrag.settings import get_settings


def main() -> int:
    s = get_settings()
    recipes_path = s.processed_dir / "recipes.jsonl"
    out_path = s.processed_dir / "metadata_provenance.jsonl"
    rows = [json.loads(line) for line in recipes_path.open(encoding="utf-8")]

    coverage: Counter[str] = Counter()
    total = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            if "tips" in (r.get("category") or []):
                continue
            total += 1
            raw_path = s.raw_dir / r["source_path"]
            text = raw_path.read_text(encoding="utf-8-sig") if raw_path.exists() else ""
            title, rest = _parse_title(text)
            preamble, _ = _split_sections(rest)
            name = r.get("name") or title
            derived = derive_all(name, preamble, text, r.get("tools"), r.get("tips"))
            payload = {k: v for k, v in derived.items() if k != "provenance" and v}
            payload["provenance"] = derived["provenance"]
            fh.write(json.dumps({"dish_id": r["dish_id"], **payload},
                                ensure_ascii=False) + "\n")
            for field in ("time_minutes", "servings", "tools", "cuisine", "flavor"):
                if r.get(field):
                    coverage[field] += 1

    print(f"派生侧车 -> {out_path}")
    for field in ("time_minutes", "difficulty", "tools", "cuisine", "flavor", "servings"):
        covered = coverage[field] if field != "difficulty" else sum(
            1 for r in rows if r.get("difficulty"))
        print(f"{field}: {covered}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
