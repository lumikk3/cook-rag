"""构建 ColBERT 晚交互索引（bge-m3 token 向量 → 128 维投影 → fp16 存 npz）。

用法：
  python scripts/build_colbert_index.py             # 增量：只补新 chunk
  python scripts/build_colbert_index.py --rebuild   # 全量重建
  python scripts/build_colbert_index.py --limit 50  # 先小样本试跑，估时间

产物：data/index/colbert/{chunks.npz, chunk_ids.json, meta.json}

说明：2962 个 chunk 在 CPU 上约 8–12 分钟，属于一次性成本；之后只在语料变化时增量补。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.retrieval.colbert import (  # noqa: E402
    MAX_DOC_TOKENS,
    ColbertIndex,
    project_matrix,
)
from cookrag.settings import get_settings  # noqa: E402


def _fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_chunks(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("chunk_id") and r.get("text"):
                rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（试跑估时）")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import numpy as np

    s = get_settings()
    out_dir = s.data_dir / "index" / "colbert"
    chunks = load_chunks(s.processed_dir / "chunks.jsonl")
    if args.limit:
        chunks = chunks[:args.limit]
    print(f"[colbert] 待处理 chunk：{len(chunks)}（max_tokens={MAX_DOC_TOKENS}）")

    old: ColbertIndex | None = None if args.rebuild else ColbertIndex.load(out_dir)
    old_row = (old.meta.get("fingerprints") or {}) if old else {}

    from cookrag.llm.embed import get_embedder
    embedder = get_embedder(s)

    proj = old.proj if old is not None else project_matrix()
    vecs_parts: list = []
    offsets: list[int] = [0]
    ids: list[str] = []
    prints: dict[str, str] = {}
    reused = 0

    # 先复用未变 chunk 的向量，再只编码新块
    todo: list[tuple[int, dict]] = []
    for i, r in enumerate(chunks):
        fp = _fingerprint(r["text"])
        cid = r["chunk_id"]
        if old is not None and old_row.get(cid) == fp:
            j = old._row.get(cid)
            if j is not None:
                seg = old.vecs[old.offsets[j]:old.offsets[j + 1]]
                ids.append(cid)
                vecs_parts.append(seg)
                offsets.append(offsets[-1] + len(seg))
                prints[cid] = fp
                reused += 1
                continue
        todo.append((i, r))

    print(f"[colbert] 复用 {reused} 条，需要编码 {len(todo)} 条")
    t0 = time.perf_counter()
    step = max(1, len(todo) // 20)
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        toks = embedder.token_vectors([r["text"] for _, r in batch],
                                     max_len=MAX_DOC_TOKENS)
        for (_, r), tok in zip(batch, toks, strict=True):
            proj_vecs = (tok @ proj).astype("float16")
            ids.append(r["chunk_id"])
            vecs_parts.append(proj_vecs)
            offsets.append(offsets[-1] + len(proj_vecs))
            prints[r["chunk_id"]] = _fingerprint(r["text"])
        done = min(start + args.batch, len(todo))
        if done % max(1, step) < args.batch or done == len(todo):
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (len(todo) - done) if done else 0
            print(f"  编码 {done}/{len(todo)}  已用 {elapsed:.0f}s  预计剩余 {eta:.0f}s")

    vecs = (np.concatenate(vecs_parts, axis=0) if vecs_parts
            else np.zeros((0, proj.shape[1]), "float16"))
    offsets_arr = np.array(offsets, dtype="int64")
    meta = {
        "model": str(Path(s.embed_model_path).name),
        "dim": int(proj.shape[1]),
        "max_doc_tokens": MAX_DOC_TOKENS,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "chunks": len(ids),
        "tokens": int(offsets_arr[-1]) if len(offsets_arr) else 0,
        "fingerprints": prints,
        "note": "bge-m3 token 隐状态 + 128 维投影 + MaxSim（ColBERT 风格晚交互）",
    }
    idx = ColbertIndex(vecs, offsets_arr, ids, proj, meta)
    idx.save(out_dir, meta=meta)
    took = time.perf_counter() - t0
    size_mb = (out_dir / "chunks.npz").stat().st_size / 1e6
    print(f"[colbert] 完成：{len(ids)} chunk / {meta['tokens']} token，"
          f"新增编码 {len(todo)} 条用时 {took:.0f}s，产物 {size_mb:.1f}MB → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
