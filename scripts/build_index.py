"""全量索引构建（T3 验收入口）：recipes.jsonl -> chunks -> 三库。

用法：python scripts/build_index.py [--prune]
幂等：按 dish_id 覆盖写。缺 recipes.jsonl 时自动先跑 parser。
--prune：索引完成后删除「不在本轮 manifest」的孤儿 dish（语料删菜后的旧 chunk）。
"""
from __future__ import annotations

import argparse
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
from cookrag.ingest.verify import warnings_report  # noqa: E402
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


def _prune_orphans(s, keep_ids: set[str], vec, kw, dry_run: bool = False) -> dict:
    """按 manifest 差量删除孤儿 dish：Milvus/ES 里 dish_id 不在本轮语料集合的全部清掉。

    DECISION: 只清 Milvus/ES。Neo4j 的图由 scripts/build_graph.py 统一重建（MERGE 语义，
    孤儿节点在 --rebuild 时随 wipe 消失），此处不重复实现图删除。
    """
    # 复用 ingest/verify 的全量列举（query_iterator / scroll），保证口径一致
    from cookrag.ingest.verify import _es_ids, _milvus_ids
    out: dict = {}

    existing, ok = _milvus_ids(s)
    if not ok:
        print("[index][prune] Milvus 不可用：无法列出现有 dish_id，跳过删除"
              "（dry-run 提示：库可用时本步将按 manifest 差量删孤儿）")
        out["milvus"] = {"status": "unavailable"}
    else:
        orphans = sorted(existing - keep_ids)
        row: dict = {"existing": len(existing), "orphans": len(orphans),
                     "deleted": 0, "dry_run": dry_run}
        if dry_run:
            print(f"[index][prune][dry-run] Milvus 将删除 {len(orphans)} 个孤儿 dish"
                  f"，样例: {orphans[:10]}")
        else:
            for i in range(0, len(orphans), 500):
                batch = orphans[i:i + 500]
                lit = ", ".join(f'"{d}"' for d in batch)
                vec._client.delete(s.milvus_collection, filter=f"dish_id in [{lit}]")
                row["deleted"] += len(batch)
            print(f"[index][prune] Milvus 删除孤儿 dish {row['deleted']} 个"
                  f"（既有 {row['existing']}，保留 {len(keep_ids)}）")
        out["milvus"] = row

    if kw is None:
        print("[index][prune] ES 不可用（degraded）：keyword 侧孤儿跳过，"
              "ES 就绪后重跑本脚本并加 --prune 即可补清")
        out["es"] = {"status": "degraded"}
    else:
        existing, ok = _es_ids(s)
        if not ok:
            print("[index][prune] ES 查询失败：跳过删除（dry-run 提示："
                  "查询可用时本步将按 manifest 差量删孤儿）")
            out["es"] = {"status": "unavailable"}
        else:
            orphans = sorted(existing - keep_ids)
            row = {"existing": len(existing), "orphans": len(orphans),
                   "deleted": 0, "dry_run": dry_run}
            if dry_run:
                print(f"[index][prune][dry-run] ES 将删除 {len(orphans)} 个孤儿 dish"
                      f"，样例: {orphans[:10]}")
            else:
                for i in range(0, len(orphans), 500):
                    batch = orphans[i:i + 500]
                    for idx in (kw.index, kw._name_index):
                        # ES 8.x 客户端不再收 body=，用 query= 关键字参数
                        resp = kw._es.delete_by_query(
                            index=idx, query={"terms": {"dish_id": batch}},
                            conflicts="proceed", refresh=True)
                        row["deleted"] += int(resp.get("deleted") or 0)
                print(f"[index][prune] ES 删除孤儿文档 {row['deleted']} 条"
                      f"（涉及孤儿 dish {len(orphans)} 个）")
            out["es"] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    # DECISION: --prune 默认关闭——删除是破坏性操作，且 Milvus/ES 可能被其他来源共用；
    # 日常全量重建（语料删过菜）显式加 --prune 才做差量清理。
    ap.add_argument("--prune", action="store_true",
                    help="索引完成后删除不在本轮 manifest 的孤儿 dish")
    ap.add_argument("--prune-dry-run", action="store_true",
                    help="只报告将删除的孤儿，不实际删除（隐含启用 --prune 的检查）")
    args = ap.parse_args()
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
    print(f"Neo4j   dishes : {graph.counts()}")
    print(f"chunks.jsonl   : {total_chunks} (期望 2500-4500)")
    in_range = 2500 <= total_chunks <= 4500
    print(f"块数范围       : {'OK' if in_range else 'WARN'}")

    # 解析降级门禁：parse_warnings 里「ingredients/steps 为空」的占比超阈值 → 退出码非 0
    warn = warnings_report(recipes)
    print("=== 解析降级门禁 ===")
    print(json.dumps(warn, ensure_ascii=False))
    if not warn.get("pass"):
        print(f"[index] WARN 降级解析占比 {warn['ratio']} > 阈值 {warn['threshold']}："
              f"{warn['degraded_docs']}/{warn['total']} 篇文档，"
              f"原因分布 {warn['by_reason']}——请检查语料/解析规则", file=sys.stderr)

    # 按 manifest 差量删除孤儿 dish（语料删菜后的旧 chunk）
    if args.prune or args.prune_dry_run:
        keep_ids = {r["dish_id"] for r in recipes}
        report_prune = _prune_orphans(s, keep_ids, vec, kw,
                                      dry_run=args.prune_dry_run and not args.prune)
        print("=== prune 结果 ===")
        print(json.dumps(report_prune, ensure_ascii=False))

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
    # DECISION: parse_warnings 超阈值与块数/抽检失败同级，都要让退出码非 0，
    # 否则「降级入库」在 CI 里永远绿灯。
    return 0 if (in_range and all_ok and warn.get("pass")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
