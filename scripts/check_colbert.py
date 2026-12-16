"""ColBERT 通道体检：索引能不能加载、query 编码耗时、MaxSim 排序是否合理。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cookrag.llm.embed import get_embedder  # noqa: E402
from cookrag.retrieval.colbert import get_colbert  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


def main() -> int:
    s = get_settings()
    emb = get_embedder(s)
    ch = get_colbert(s, emb)
    print("available:", ch is not None and ch.available)
    if ch is None:
        return 1
    ch._ensure()
    idx = ch._index
    print("chunks:", len(idx.chunk_ids), "dim:", idx.proj.shape)

    qs = ["黄焖鸡怎么做才不腥，焯水那一步和直接下锅比有什么区别",
          "糖醋排骨怎么调汁才挂得住，先炸还是先炖哪个顺序更对"]
    for q in qs:
        t0 = time.perf_counter()
        vec = ch.encode_query(q)
        t1 = time.perf_counter()
        ranked = ch.rank(q, idx.chunk_ids[:300])
        t2 = time.perf_counter()
        print(f"\nQ: {q}")
        print(f"  编码 {len(vec)} token, {(t1-t0)*1000:.0f}ms；打分 {len(idx.chunk_ids[:300])} 条 "
              f"{(t2-t1)*1000:.0f}ms")
        for cid, sc in ranked[:3]:
            print(f"  {sc:.3f}  {cid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
