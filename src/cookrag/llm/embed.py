"""嵌入提供者（规格书 6.1 / 8.1）：bge-m3，1024 维。懒加载，缺模型时给清晰错误。"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Any, cast

from ..common.logging import get_logger
from ..settings import Settings, get_settings

log = get_logger("embed")
DIM = 1024


class EmbeddingProvider(ABC):
    dim: int = DIM

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def token_vectors(self, texts: list[str], max_len: int = 160) -> list:
        """token 级隐状态（晚交互用）。默认不支持，由 bge-m3 实现。

        返回 list[np.ndarray]，每条形状 (n_tokens, 1024)，已去掉特殊符号。
        """
        raise NotImplementedError("这个嵌入器不支持 token 级向量")


class BgeM3Embedder(EmbeddingProvider):
    """用 sentence-transformers 加载 BAAI/bge-m3；模型在本地路径或从 HF 下载。"""

    def __init__(self, model_path: str) -> None:
        from sentence_transformers import SentenceTransformer  # lazy
        self._model = SentenceTransformer(model_path)
        if self._model.get_sentence_embedding_dimension() != DIM:
            log.warning("embed_dim_unexpected", got=self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def token_vectors(self, texts: list[str], max_len: int = 160,
                      batch_size: int = 16) -> list:
        """复用同一个 SentenceTransformer 权重取 token 级隐状态，避免再加载一份 2GB 模型。

        attention_mask 里的 padding 会被剔除，`[CLS]/[SEP]` 这类特殊符号也去掉——
        晚交互只对真实词元做 MaxSim，掺进特殊符号会把短句分数系统性抬高。
        """
        import numpy as np
        import torch

        st = self._model
        tokenizer = st.tokenizer
        # sentence-transformers 的类型标注把 auto_model 推断成 Tensor，实际是 nn.Module
        model = cast(Any, st[0].auto_model)
        skip_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}
        out: list = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = tokenizer(batch, return_tensors="pt", truncation=True,
                                max_length=max_len, padding=True)
                hidden = model(**enc).last_hidden_state  # (B, T, 1024)
                mask = enc["attention_mask"].bool()
                ids = enc["input_ids"]
                skip = torch.zeros_like(mask)
                for sid in skip_ids:
                    if sid is not None:
                        skip |= ids == sid
                keep = mask & ~skip
                for b in range(hidden.shape[0]):
                    vecs = hidden[b][keep[b]].float().numpy()
                    out.append(vecs if len(vecs) else np.zeros((1, hidden.shape[-1]), "float32"))
        return out


class HashFakeEmbedder(EmbeddingProvider):
    """确定性伪嵌入（仅测试 / 离线冒烟用，不进生产评估）。dim 1024，文本哈希投影。"""

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # 重复哈希填充到 1024 维并 L2 归一化
            raw = (h * ((DIM // len(h)) + 1))[:DIM]
            vec = [(b - 128) / 128 for b in raw]
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


# 进程内单例缓存：bge-m3 权重 ~1GB，eval-full 多次 get_pipeline 会重复加载导致 OOM。
# 按 (offline_mode, 模型路径) 为 key，离线/真实与不同路径互不影响。
_EMBEDDER_CACHE: dict[tuple, EmbeddingProvider] = {}


def get_embedder(settings: Settings | None = None) -> EmbeddingProvider:
    s = settings or get_settings()
    key = (s.offline_mode, s.embed_model_path)
    cached = _EMBEDDER_CACHE.get(key)
    if cached is not None:
        return cached
    emb: EmbeddingProvider
    if s.offline_mode:
        log.warning("offline_mode using hash fake embedder — 仅供冒烟，不进评估")
        emb = HashFakeEmbedder()
    else:
        path = s.embed_model_path
        try:
            emb = BgeM3Embedder(path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"无法加载嵌入模型 {path}：{exc}。请下载 bge-m3 到该路径，"
                f"或设 OFFLINE_MODE=1 冒烟。"
            ) from exc
    _EMBEDDER_CACHE[key] = emb
    return emb
