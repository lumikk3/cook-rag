"""实体链接（方案 5.1）：词典最长匹配 → 向量近邻 → LLM 判别，三级兜底。

全部落空时返回空 `LinkedEntities`，图通道直接 off——不再像 v1 那样拿整句问句去
`i.name IN $terms` 精确匹配（那必然 0 命中，纯属空转）。
"""
from __future__ import annotations

import json
import re
import time

from ..common.logging import get_logger
from ..graph import schema
from ..graph.normalize import norm
from ..settings import Settings, get_settings
from .graph_store import LinkedEntities, normalize_surface

log = get_logger("graph.link")

_VOCAB_CACHE: dict[str, dict[str, dict[str, str]]] = {}
_VEC_CACHE: dict[str, tuple[list[str], object]] = {}
_MAX_SURFACE = 10


def _vocab(store) -> dict[str, dict[str, str]]:
    key = f"{id(store)}"
    if key not in _VOCAB_CACHE:
        _VOCAB_CACHE[key] = store.vocabulary()
    return _VOCAB_CACHE[key]


def _entity_vectors(settings: Settings, vocab: dict[str, dict[str, str]]):
    """实体名向量（首次现算并落盘，之后直接读 npz）。"""
    import numpy as np
    path = settings.data_dir / "index" / "entity_vectors.npz"
    key = str(path)
    if key in _VEC_CACHE:
        return _VEC_CACHE[key]
    if path.exists():
        try:
            data = np.load(path, allow_pickle=True)
            surfaces = list(data["surfaces"])
            vecs = data["vecs"]
            _VEC_CACHE[key] = (surfaces, vecs)
            return surfaces, vecs
        except Exception:  # noqa: BLE001
            pass
    surfaces = sorted(vocab)[:1200]
    if not surfaces:
        return [], None
    try:
        from ..llm.embed import get_embedder
        vecs = np.asarray(get_embedder(settings).embed(surfaces), dtype="float32")
    except Exception as exc:  # noqa: BLE001
        log.warning("entity_vector_build_failed", error=str(exc)[:120])
        return [], None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, surfaces=np.array(surfaces), vecs=vecs)
    except Exception:  # noqa: BLE001
        pass
    _VEC_CACHE[key] = (surfaces, vecs)
    return surfaces, vecs


def _dict_match(query: str, vocab: dict[str, dict[str, str]]) -> tuple[list[tuple[int, int, str, str]], str]:
    """最长优先、命中后掩码，避免「土豆」误配「土豆淀粉」的子串。"""
    text = normalize_surface(query)
    masked = [" "] * len(text)
    hits: list[tuple[int, int, str, str]] = []
    for start in range(len(text)):
        if masked[start] != " ":
            continue
        for end in range(min(len(text), start + _MAX_SURFACE), start, -1):
            span = text[start:end]
            if span in vocab and all(c == " " for c in masked[start:end]):
                for i in range(start, end):
                    masked[i] = "□"
                hits.append((start, end, span, vocab[span]["label"]))
                break
    return hits, text


def link_sync(query: str, settings: Settings | None = None, store=None,
              extra_terms: list[str] | None = None) -> tuple[LinkedEntities, list[str]]:
    """同步两级（词典 + 向量）。返回 (链接结果, LLM 备选候选)。

    LLM 判别放在 async 版里做：link() 会被 async 管道调用，
    在这里 `asyncio.run` 会撞上已有事件循环。
    """
    s = settings or get_settings()
    cfg = s.retrieval_cfg.get("graph", {})
    if not cfg.get("enabled", True):
        return LinkedEntities(), []
    from .graph_store import get_graph_store
    store = store or get_graph_store(s)
    vocab = _vocab(store)
    out = LinkedEntities()
    method: dict[str, str] = {}

    def _push(label: str, value: str, how: str) -> None:
        bucket = {schema.INGREDIENT: out.ingredients, schema.TOOL: out.tools,
                  schema.TECHNIQUE: out.techniques, schema.CATEGORY: out.categories,
                  schema.FLAVOR: out.flavors}.get(label)
        if bucket is None:
            return
        if value not in bucket:
            bucket.append(value)
            method[value] = how

    # 0) 意图实体优先：已经抽到的食材直接按 norm 归类
    for term in extra_terms or []:
        t = normalize_surface(term)
        if not t:
            continue
        hit = vocab.get(t)
        if hit:
            _push(hit["label"], hit["norm"], "intent")
        elif norm(t):
            out.unresolved.append(t)

    # 1) 词典最长匹配
    hits, _text = _dict_match(query, vocab)
    for _s, _e, surface, label in hits:
        _push(label, vocab[surface]["norm"], "alias")

    if not out.empty:
        out.method = method
        return out, []

    # 2) 向量近邻：整句编码一次，与实体名向量比余弦
    threshold = float(cfg.get("link_threshold", 0.88))
    surfaces, vecs = _entity_vectors(s, vocab)
    llm_candidates: list[str] = []
    if surfaces and vecs is not None:
        try:
            top = _top_surfaces(query, surfaces, vecs)
            picked = [(surface, sc) for surface, sc in top if sc >= threshold]
            llm_candidates = [surface for surface, _ in top][:3]
            for surface, _score in picked:
                hit = vocab.get(surface)
                if hit:
                    _push(hit["label"], hit["norm"], "vector")
            if picked:
                out.method = method
                return out, llm_candidates
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_link_vector_failed", error=str(exc)[:120])

    out.method = method
    return out, llm_candidates


async def link(query: str, settings: Settings | None = None, store=None,
               extra_terms: list[str] | None = None, *, use_llm: bool = True) -> LinkedEntities:
    """三级兜底：词典 → 向量 → LLM。LLM 只在前面全落空时跑一次。

    `use_llm=False` 用于评测在快模型不可用时锁定「词典+向量」口径，
    避免每条 query 都等一次 30s 超时；生产路径默认仍开启。
    """
    s = settings or get_settings()
    linked, llm_candidates = link_sync(query, s, store, extra_terms)
    if (use_llm and linked.empty and llm_candidates
            and s.retrieval_cfg.get("graph", {}).get("link_llm", True)
            and not s.offline_mode):
        try:
            got = await _llm_link(query, llm_candidates)
            from .graph_store import get_graph_store
            vocab = _vocab(store or get_graph_store(s))
            for surface in got:
                hit = vocab.get(surface)
                if not hit:
                    continue
                value = hit["norm"]
                if hit["label"] == schema.INGREDIENT and value not in linked.ingredients:
                    linked.ingredients.append(value)
                    linked.method[value] = "llm"
                elif hit["label"] == schema.TOOL and value not in linked.tools:
                    linked.tools.append(value)
                    linked.method[value] = "llm"
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_link_llm_failed", error=str(exc)[:120])
    return linked


def _top_surfaces(query: str, surfaces: list[str], vecs):
    if not surfaces or vecs is None:
        return []
    try:
        import numpy as np

        from ..llm.embed import get_embedder
        qv = np.asarray(get_embedder(get_settings()).embed([query])[0], dtype="float32")
        sims = vecs @ qv / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(qv) + 1e-9)
        order = sims.argsort()[::-1][:3]
        return [(surfaces[i], float(sims[i])) for i in order]
    except Exception:  # noqa: BLE001
        return []


async def link_timed(query: str, settings: Settings | None = None, store=None,
                     extra_terms: list[str] | None = None, *,
                     use_llm: bool = True) -> tuple[LinkedEntities, float]:
    t0 = time.perf_counter()
    linked = await link(query, settings=settings, store=store, extra_terms=extra_terms,
                        use_llm=use_llm)
    return linked, round((time.perf_counter() - t0) * 1000, 1)


async def _llm_link(query: str, candidates: list[str]) -> list[str]:
    from ..llm.client import get_llm
    prompt = (f"用户问句：{query}\n候选实体：{'、'.join(candidates)}\n"
              "判断问句里是否真的提到了这些候选中的食材/工具/技法，只输出 JSON："
              '{"matched": ["..."], "none": false}。没提到就给空数组并在 none 里写 true。')
    raw = await get_llm().generate("你是实体链接判别器，只输出 JSON。", prompt,
                                   fast=True, temperature=0.0,
                                   no_think=True, max_tokens=300, timeout_s=30)
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [str(x) for x in (data.get("matched") or [])][:3]
