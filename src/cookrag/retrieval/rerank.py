"""重排（规格书 9.3 / 16.3）：交叉编码器打分 + MMR 去重 + 阈值截断。"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..common.logging import get_logger
from ..common.models import Hit
from ..settings import Settings, get_settings

log = get_logger("rerank")


class Reranker(ABC):
    @abstractmethod
    def score(self, query: str, candidates: list[tuple[str, str]]) -> list[float]:
        """对 (dish_id, text) 列表打分，返回 0-1 分数。"""


class BgeReranker(Reranker):
    def __init__(self, model_path: str, *, max_length: int = 256) -> None:
        from sentence_transformers import CrossEncoder
        # 截断长度可配：CPU 上 128 token 能把 6-8 条候选压进 5s 预算，
        # 同时保留「用料 + 步骤开头」的判断依据。
        self._model = CrossEncoder(model_path, max_length=max_length)

    def score(self, query: str, candidates: list[tuple[str, str]]) -> list[float]:
        if not candidates:
            return []
        pairs = [[query, text] for _, text in candidates]
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]


class FakeReranker(Reranker):
    """离线冒烟：用字符重合度做伪分数，不进评估。"""

    def score(self, query: str, candidates: list[tuple[str, str]]) -> list[float]:
        qchars = set(query)
        return [len(qchars & set(text)) / max(len(qchars), 1) for _, text in candidates]


# 进程内单例缓存：bge-reranker 权重 ~2GB，eval-full 多次 get_pipeline 重复加载会 OOM。
_RERANKER_CACHE: dict[tuple, Reranker] = {}


def get_reranker(settings: Settings | None = None) -> Reranker:
    s = settings or get_settings()
    # retrieval.yaml 的 rerank.model 作为缓存标识的一部分：换模型不会复用旧权重实例
    model_tag = str((s.retrieval_cfg.get("rerank") or {}).get("model") or "")
    max_length = int((s.retrieval_cfg.get("rerank") or {}).get("max_length", 256))
    key = (s.offline_mode, s.rerank_model_path, model_tag, max_length)
    cached = _RERANKER_CACHE.get(key)
    if cached is not None:
        return cached
    r: Reranker
    if s.offline_mode:
        r = FakeReranker()
    else:
        try:
            r = BgeReranker(s.rerank_model_path, max_length=max_length)
        except Exception as exc:  # noqa: BLE001
            log.warning("reranker_unavailable_fallback_fake", error=str(exc))
            r = FakeReranker()
    _RERANKER_CACHE[key] = r
    return r


def _mmr(hits: list[Hit], texts: dict[str, str], scores: dict[str, float],
         lam: float, top_n: int) -> list[Hit]:
    """最大边界相关：在相关性与去冗余间权衡，lam=1 纯相关。"""
    selected: list[Hit] = []
    remaining = list(hits)
    while remaining and len(selected) < top_n:
        def mmr_score(h: Hit) -> float:
            rel = lam * scores.get(h.dish_id, 0.0)
            red = max(
                (_overlap(texts.get(h.dish_id, ""), texts.get(s.dish_id, "")) for s in selected),
                default=0.0,
            )
            return rel - (1 - lam) * red
        best = max(remaining, key=mmr_score)
        selected.append(best)
        remaining.remove(best)
    return selected


def _overlap(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def rerank(
    query: str,
    hits: list[Hit],
    chunk_texts: dict[str, str],
    reranker: Reranker,
    *,
    enabled: bool = True,
    top_n: int = 5,
    min_score: float = 0.25,
    mmr_lambda: float = 0.7,
    candidate_mult: int = 3,
    text_chars: int = 700,
) -> tuple[list[Hit], bool]:
    """返回 (最终命中, 是否降级)。

    DECISION: 不做绝对阈值截断。bge-reranker 对「想吃有肉的硬菜」这类陈述句的
    绝对分数只有 0.05 量级（问句才上 0.5+），按 0.25 截会把全部候选判死、
    每个请求都退化成融合顺序。重排只负责排序，够不够用交给 judge 判定。
    """
    if not hits:
        return [], True
    if not enabled:
        return hits[:top_n], True
    cand_limit = top_n * max(1, candidate_mult)
    # 每条候选只取前 text_chars 字：超长文本是 cross-encoder 慢的主因。
    candidates = [(h.dish_id, (chunk_texts.get(h.dish_id) or "")[:text_chars])
                  for h in hits[:cand_limit]]
    try:
        scores_list = reranker.score(query, candidates)
    except Exception as exc:  # noqa: BLE001
        log.warning("rerank_failed_degraded", error=str(exc))
        return hits[:top_n], True
    if not scores_list:
        return hits[:top_n], True
    scores = {did: s for (did, _), s in zip(candidates, scores_list, strict=True)}
    chosen = _mmr(hits[:cand_limit], chunk_texts, scores, mmr_lambda, top_n)
    # 把重排分写回 hit.score：后面的 trace / 引用展示的就是「重排相关度」，
    # 而不是 RRF 倒数排名和（0.0x 量级，展示出来就是一堆噪声）
    chosen = [h.model_copy(update={"score": round(float(scores.get(h.dish_id, 0.0)), 4)})
              for h in chosen]
    return chosen, False
