"""ColBERT 风格晚交互（bge-m3 token 向量 + MaxSim）。

为什么不用官方 ColBERTv2 权重：`colbert-ir/colbertv2.0` 是英文语料训练的 BERT 多向量模型，
中文按字切分后语义基本失效。这里复用已经在跑的 bge-m3 编码器取 token 级隐状态，
打分机制与 ColBERT 完全一致（文档多向量 + 查询多向量 + MaxSim），只是编码器换成中文强模型。

规模与成本（本语料 2962 个 chunk）：
- 索引一次性：CPU 约 8–12 分钟，产物 60–90MB（fp16、128 维投影）；
- 查询：查询编码 ~0.1s + 300 条候选 MaxSim ~20ms；
- 不调 LLM，token 成本 0。

定位：它是「精排前的一层词级把关」，不是替代向量检索。文档向量由主检索（vector/keyword/graph）
先粗筛出 300 条，再由它做 token 级重打分，避免全库暴力 MaxSim。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common.logging import get_logger
from ..settings import Settings, get_settings

log = get_logger("retrieval.colbert")

DIM = 128          # 投影后的 token 维度（ColBERT 惯例是 128）
PROJ_SEED = 20261215
MAX_DOC_TOKENS = 160


def project_matrix(in_dim: int = 1024, dim: int = DIM, seed: int = PROJ_SEED):
    """固定种子的随机正交投影：1024 → 128，可复现，构建与查询必须用同一份。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, dim)).astype("float32")
    mat /= np.sqrt(in_dim)
    # 列归一化，避免不同维度尺度差太多
    mat /= np.linalg.norm(mat, axis=0, keepdims=True) + 1e-9
    return mat


class ColbertIndex:
    """内存里的晚交互索引：token 向量扁平存放 + 偏移表，按 chunk_id 查。"""

    def __init__(self, vecs, offsets, chunk_ids: list[str], proj, meta: dict | None = None):
        self.vecs = vecs                  # (N_tokens, DIM) fp16
        self.offsets = offsets            # (N_chunks + 1,) int64
        self.chunk_ids = chunk_ids
        self.proj = proj                  # (1024, DIM) float32
        self.meta = meta or {}
        self._row = {cid: i for i, cid in enumerate(chunk_ids)}

    # ---------- 读写 ----------
    @classmethod
    def load(cls, root: Path) -> ColbertIndex | None:
        npz = root / "chunks.npz"
        ids_file = root / "chunk_ids.json"
        if not npz.exists() or not ids_file.exists():
            return None
        import numpy as np
        data = np.load(npz)
        chunk_ids = json.loads(ids_file.read_text(encoding="utf-8"))
        meta_file = root / "meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        if len(chunk_ids) != len(data["offsets"]) - 1:
            log.warning("colbert_index_inconsistent", chunks=len(chunk_ids),
                        offsets=len(data["offsets"]))
            return None
        return cls(data["vecs"], data["offsets"], chunk_ids, data["proj"], meta)

    def save(self, root: Path, meta: dict | None = None) -> None:
        import numpy as np
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / "chunks.npz", vecs=self.vecs, offsets=self.offsets,
                            proj=self.proj)
        (root / "chunk_ids.json").write_text(json.dumps(self.chunk_ids, ensure_ascii=False),
                                            encoding="utf-8")
        (root / "meta.json").write_text(json.dumps(self.meta if meta is None else meta,
                                                   ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    # ---------- 打分 ----------
    def _doc_vecs(self, i: int):
        return self.vecs[self.offsets[i]:self.offsets[i + 1]]

    def score(self, query_vecs, chunk_ids: list[str]) -> dict[str, float]:
        """对给定 chunk 做 MaxSim：每个查询词元取文档里最相似的词元，再求和。

        一次性把候选 chunk 的 token 向量拼成一个大矩阵做一次矩阵乘，再用 reduceat
        按 chunk 边界取 max——逐 chunk 循环（300 段 × 反复 fp16→fp32 转换）实测要 0.7–3s，
        向量化后是同量级里最快的一步，不该成为整条链路的瓶颈。
        """
        import numpy as np
        if query_vecs is None or len(query_vecs) == 0 or not chunk_ids:
            return {}
        q = np.asarray(query_vecs, dtype="float32")
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9

        rows: list[int] = []
        kept: list[str] = []
        spans: list[tuple[int, int]] = []
        total = 0
        for cid in chunk_ids:
            i = self._row.get(cid)
            if i is None:
                continue
            s, e = int(self.offsets[i]), int(self.offsets[i + 1])
            if e <= s:
                continue
            rows.append(i)
            kept.append(cid)
            spans.append((total, total + (e - s)))
            total += e - s
        if not rows:
            return {}

        blocks = [self.vecs[int(self.offsets[i]):int(self.offsets[i + 1])] for i in rows]
        d = np.concatenate(blocks).astype("float32")
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        sim = q @ d.T                                  # (q_tokens, all_doc_tokens)
        starts = np.array([s for s, _ in spans], dtype="int64")
        per_chunk = np.maximum.reduceat(sim, starts, axis=1)   # (q_tokens, n_chunks)
        sums = per_chunk.sum(axis=0)
        return {cid: float(sums[k]) for k, cid in enumerate(kept)}

    def order(self, query_vecs, chunk_ids: list[str]) -> list[tuple[str, float]]:
        scores = self.score(query_vecs, chunk_ids)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class ColbertChannel:
    """把编码、投影、索引串起来；索引缺失时安静降级，不影响主链路。"""

    def __init__(self, settings: Settings, embedder) -> None:
        self.s = settings
        self.embedder = embedder
        self.root = settings.data_dir / "index" / "colbert"
        self.max_doc_tokens = MAX_DOC_TOKENS
        self._index: ColbertIndex | None = None
        self._load_failed = False

    def _ensure(self) -> bool:
        if self._index is not None:
            return True
        if self._load_failed:
            return False
        idx = ColbertIndex.load(self.root)
        if idx is None:
            log.warning("colbert_index_missing", path=str(self.root))
            self._load_failed = True
            return False
        self._index = idx
        return True

    @property
    def available(self) -> bool:
        return self._ensure()

    def encode_query(self, query: str):
        vecs = self.embedder.token_vectors([query], max_len=self.max_doc_tokens)[0]
        proj = self._index.proj if self._index is not None else project_matrix()
        return (vecs @ proj).astype("float32")

    def rank(self, query: str, chunk_ids: list[str]) -> list[tuple[str, float]]:
        if not self._ensure():
            return []
        qv = self.encode_query(query)
        assert self._index is not None  # _ensure() 已保证
        return self._index.order(qv, chunk_ids)


_CACHE: dict[str, ColbertChannel | None] = {}


def get_colbert(settings: Settings | None = None, embedder=None) -> ColbertChannel | None:
    """进程内单例。离线模式或没有 token 级能力时返回 None，调用方直接跳过。"""
    s = settings or get_settings()
    if s.offline_mode:
        return None
    key = str(s.data_dir)
    if key in _CACHE:
        return _CACHE[key]
    if embedder is None:
        from ..llm.embed import get_embedder
        embedder = get_embedder(s)
    try:
        ch = ColbertChannel(s, embedder)
    except Exception as exc:  # noqa: BLE001
        log.warning("colbert_init_failed", error=str(exc)[:120])
        _CACHE[key] = None
        return None
    _CACHE[key] = ch
    return ch
