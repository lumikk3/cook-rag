"""ColBERT 排序质量抽查：分数分布是否有区分度、top 命中是不是该命中那道菜。"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from cookrag.llm.embed import get_embedder  # noqa: E402
from cookrag.retrieval.colbert import get_colbert  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def chunk_map() -> dict[str, str]:
    out = {}
    with (REPO / "data" / "processed" / "chunks.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["chunk_id"]] = r.get("dish_id") or ""
    return out


def main() -> int:
    s = get_settings()
    ch = get_colbert(s, get_embedder(s))
    ch._ensure()
    idx = ch._index
    dmap = chunk_map()
    rng = random.Random(7)
    pool = rng.sample(idx.chunk_ids, 800)
    for q, gold in [("黄焖鸡怎么做才不腥，焯水那一步和直接下锅比有什么区别", "黄焖鸡"),
                    ("糖醋排骨怎么调汁才挂得住，先炸还是先炖哪个顺序更对", "糖醋排骨"),
                    ("清蒸鲈鱼到底蒸几分钟，大火和小火分别要多久", "清蒸鲈鱼")]:
        sc = idx.score(ch.encode_query(q), pool)
        vals = np.array(list(sc.values()))
        top = idx.order(ch.encode_query(q), pool)[:5]
        print(f"\nQ: {q}\n  mean={vals.mean():.3f} std={vals.std():.3f} "
              f"max={vals.max():.3f} min={vals.min():.3f}")
        for cid, v in top:
            print(f"  {v:.3f}  {dmap.get(cid, '?')}")
        rank = next((i for i, (cid, _) in enumerate(idx.order(ch.encode_query(q), pool), 1)
                     if gold in dmap.get(cid, "")), None)
        print(f"  gold「{gold}」在 800 池内排名：{rank}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
