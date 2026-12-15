"""全量索引构建（T3 验收入口）：recipes.jsonl -> chunks -> 三库。

用法：python scripts/build_index.py
幂等：按 dish_id 覆盖写。缺 recipes.jsonl 时自动先跑 parser。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.common.logging import configure_logging  # noqa: E402
from cookrag.ingest.chunker import chunk_recipe  # noqa: E402
from cookrag.ingest.graph import Neo4jWriter  # noqa: E402
from cookrag.ingest.indexer import KeywordIndexer, VectorIndexer, index_recipe  # noqa: E402
from cookrag.ingest.parser import run_check  # noqa: E402
from cookrag.llm.embed import get_embedder  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


def _load_recipes(path: Path) -> list[dict]:
    if not path.exists():
        print("[index] recipes.jsonl 不存在，先运行 parser --check")
        s = get_settings()
        run_check(s.raw_dir, s.processed_dir)
    recipes = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recipes.append(json.loads(line))
    return recipes


def main() -> int:
    configure_logging("INFO")
    s = get_settings()
    recipes = _load_recipes(s.processed_dir / "recipes.jsonl")
    print(f"[index] 待索引菜谱: {len(recipes)}")

    embedder = get_embedder(s)
    vec = VectorIndexer(s.milvus_uri, s.milvus_collection)
    # DECISION: ES 未就绪时显式降级：只写 Milvus + Neo4j，keyword 通道标 degraded。
    # ES 就绪后重跑本脚本即可补全三库（不静默跳过）。
    try:
        kw = KeywordIndexer(s.es_url, s.es_index)
        kw_degraded = False
    except Exception as exc:  # noqa: BLE001
        print(f"[index] WARN ES 不可用，关键词索引降级跳过: {exc}")
        kw = None
        kw_degraded = True
    graph = Neo4jWriter(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
    graph.init_schema()

    chunks_path = s.processed_dir / "chunks.jsonl"
    total_chunks = 0
    with chunks_path.open("w", encoding="utf-8") as cf:
        for i, rdict in enumerate(recipes, 1):
            from cookrag.common.models import Recipe
            recipe = Recipe.model_validate(rdict)
            chunks = chunk_recipe(recipe)
            texts = [c.text for c in chunks]
            embeddings = embedder.embed(texts)
            index_recipe(recipe, chunks, embeddings, vec, kw, graph)
            for c in chunks:
                cf.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
            total_chunks += len(chunks)
            if i % 50 == 0:
                print(f"[index] 进度 {i}/{len(recipes)} 累计块数 {total_chunks}")

    print("=== 三库计数 ===")
    print(f"Milvus  chunks : {vec.count()}")
    print(f"ES      chunks : {kw.count() if kw else 'DEGRADED (ES 不可用)'}")
    print(f"Neo4j   dishes : {graph.count()}")
    print(f"chunks.jsonl   : {total_chunks} (期望 2500-4500)")
    in_range = 2500 <= total_chunks <= 4500
    print(f"块数范围       : {'OK' if in_range else 'WARN'}")

    # 三库一致性抽检：取 3 个 dish_id，确认各库都有（ES 降级时只检 milvus+neo4j）
    sample = [r["dish_id"] for r in recipes[:3]]
    print("=== 一致性抽检 ===")
    all_ok = True
    for did in sample:
        v = vec._client.query(s.milvus_collection, filter=f'dish_id == "{did}"', limit=1)
        e = kw._es.count(index=s.es_index, q=f'dish_id:"{did}"')["count"] if kw else -1
        with graph._driver.session() as sess:
            rec = sess.run("MATCH (d:Dish {dish_id:$id}) RETURN count(d) AS c", id=did).single()
            g = int(rec["c"]) if rec else 0
        ok = bool(v) and (e > 0 if kw else True) and g > 0
        all_ok = all_ok and ok
        es_txt = str(e) if kw else "skip"
        print(f"  {did}: milvus={len(v)} es={es_txt} neo4j={g} -> {'OK' if ok else 'MISS'}")

    vec.close()
    if kw:
        kw.close()
    graph.close()
    if kw_degraded:
        print("[index] DEGRADED: ES 未参与索引，keyword 检索通道降级；ES 就绪后请重跑本脚本。")
    return 0 if (in_range and all_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
