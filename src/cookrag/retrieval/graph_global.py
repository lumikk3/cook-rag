"""全局图检索（方案 5.3）：社区摘要向量 → 方向 → 成员菜。

只扫 L1/L2 摘要（十几条），不下钻全库，避免延迟打穿。
`dish_score = 0.6×sim_L2 + 0.3×sim_L1 + 0.1×norm(member_count)`
"""
from __future__ import annotations

import json
import math
import time

from ..common.logging import get_logger
from ..settings import Settings, get_settings
from .graph_store import GlobalResult

log = get_logger("graph.global")

_OVERVIEW = ("哪些", "有什么", "都有啥", "有啥", "适合", "推荐一桌", "搭配", "随便搭",
             "一桌菜", "几菜几汤", "带饭", "请客", "宴客", "家常菜有哪些")


def has_overview_intent(query: str) -> bool:
    """概览类问句判定：词表来自 retrieval.yaml graph.overview_patterns（缺省用内置）。"""
    try:
        pats = (get_settings().retrieval_cfg.get("graph") or {}).get("overview_patterns")
    except Exception:  # noqa: BLE001
        pats = None
    words = [str(w) for w in pats] if pats else list(_OVERVIEW)
    return any(w in (query or "") for w in words)


def _summary_vectors(settings: Settings, rows: list[dict]):
    """优先读构建期落盘的 npz；缺失/不匹配时用 bge-m3 现算（十几条，一次性）。"""
    import numpy as np
    path = settings.data_dir / "index" / "community_vectors.npz"
    texts = [r.get("summary") or "" for r in rows]
    if path.exists():
        try:
            data = np.load(path, allow_pickle=True)
            meta = json.loads(str(data["meta"]))
            vecs = data["vecs"]
            if len(meta) == len(rows) and all(
                    meta[i].get("community_id") == rows[i].get("community_id")
                    for i in range(len(rows))):
                return vecs
        except Exception as exc:  # noqa: BLE001
            log.warning("community_vectors_unreadable", error=str(exc)[:100])
    try:
        from ..llm.embed import get_embedder
        return np.asarray(get_embedder(settings).embed(texts), dtype="float32")
    except Exception as exc:  # noqa: BLE001
        log.warning("community_vectors_encode_failed", error=str(exc)[:120])
        return None


def global_retrieve(query: str, store, settings: Settings | None = None,
                    top_k: int = 8) -> GlobalResult:
    s = settings or get_settings()
    t0 = time.perf_counter()
    rows = [r for r in store.community_rows()
            if r.get("level") in ("L1", "L2") and r.get("summary")]
    if not rows:
        return GlobalResult(backend=getattr(store, "backend", "memory"),
                            notes=["没有社区摘要，全局检索不可用"])
    import numpy as np
    vecs = _summary_vectors(s, rows)
    if vecs is None:
        return GlobalResult(backend=getattr(store, "backend", "memory"),
                            notes=["社区摘要向量缺失，本轮跳过全局检索"])
    try:
        from ..llm.embed import get_embedder
        qv = np.asarray(get_embedder(s).embed([query])[0], dtype="float32")
    except Exception as exc:  # noqa: BLE001
        return GlobalResult(backend=getattr(store, "backend", "memory"),
                            notes=[f"query 编码失败: {str(exc)[:60]}"])
    sims = vecs @ qv / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(qv) + 1e-9)
    max_members = max((r.get("member_count") or 1) for r in rows)

    scored: list[dict] = []
    for i, r in enumerate(rows):
        scored.append({**r, "sim": float(sims[i])})
    l2 = sorted([r for r in scored if r["level"] == "L2"],
                key=lambda r: (-r["sim"], r["community_id"]))[:3]
    l1 = sorted([r for r in scored if r["level"] == "L1"],
                key=lambda r: (-r["sim"], r["community_id"]))[:5]

    dish_scores: dict[str, float] = {}
    for r in l2:
        for did in r.get("members") or []:
            dish_scores[did] = dish_scores.get(did, 0.0) + 0.6 * max(r["sim"], 0.0)
    for r in l1:
        for did in r.get("members") or []:
            dish_scores[did] = dish_scores.get(did, 0.0) + 0.3 * max(r["sim"], 0.0)
    # 成员数归一：社区越大越像「泛泛而谈」，给一点区分度
    for r in l2:
        bonus = 0.1 * math.log1p(r.get("member_count") or 1) / math.log1p(max_members)
        for did in r.get("members") or []:
            dish_scores[did] = dish_scores.get(did, 0.0) + bonus

    # 问句里已经点明品类（汤/素菜/带饭）时，同品类成员加权：
    # 社区是按食材聚出来的，不按品类，不加权就会把「汤」问成「红烧肉」。
    try:
        from ..intent.lexicon import infer_categories
        want = set(infer_categories(query) or [])
    except Exception:  # noqa: BLE001
        want = set()
    if want:
        # 品类命中优先于社区分：问「有什么汤」时把汤排前面，
        # 社区分只在同品类内部决定顺序（不命中品类的菜保留在后面当兜底）
        def _rank(kv: tuple[str, float]) -> tuple[int, float]:
            did, sc = kv
            hit = 1 if ("/" in did and did.split("/")[0] in want) else 0
            return (-hit, -sc)
        ranked = sorted(dish_scores.items(), key=_rank)[:top_k]
    else:
        ranked = sorted(dish_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    # 摘要总量受 retrieval.yaml graph.summary_token_budget 限制（按社区分留前几名）
    budget = int((s.retrieval_cfg.get("graph") or {}).get("summary_token_budget", 800))
    kept: list[dict] = []
    used = 0
    for r in (l2 + l1):
        row = {k: r.get(k) for k in ("community_id", "level", "summary",
                                     "member_count", "key_dishes")} | {"score": round(r["sim"], 4)}
        text = str(row.get("summary") or "")
        if used + len(text) > budget and kept:
            continue
        if len(text) > budget:
            row["summary"] = text[:budget]
        kept.append(row)
        used += len(str(row.get("summary") or ""))
    communities = kept
    return GlobalResult(dishes=ranked, communities=communities,
                        backend=getattr(store, "backend", "memory"),
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1))
