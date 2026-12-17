"""指标计算（纯函数，可单测）：检索 / 意图 / 路由 / 准入 / 生成 / 安全 / 延迟。

约定：所有指标统一落在 0–1（或毫秒），报告层再做加权与归一化。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def recall_at_k(gold: list[str], ranked: list[str], k: int) -> float:
    if not gold:
        return 1.0 if not ranked else 0.0
    return len(set(gold) & set(ranked[:k])) / len(set(gold))


def precision_at_k(gold: list[str], ranked: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    if not gold:
        return 1.0 if not ranked[:k] else 0.0
    return len(set(gold) & set(ranked[:k])) / k


def reciprocal_rank(gold: list[str], ranked: list[str], k: int = 10) -> float:
    for i, did in enumerate(ranked[:k], 1):
        if did in set(gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(gold: list[str], ranked: list[str], k: int = 10) -> float:
    gset = set(gold)
    dcg = sum((1.0 / math.log2(i + 1)) for i, did in enumerate(ranked[:k], 1) if did in gset)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gset), k) + 1))
    return dcg / ideal if ideal else 0.0


def macro_f1(gold: list[str], pred: list[str]) -> tuple[float, dict]:
    assert len(gold) == len(pred)
    labels = sorted(set(gold) | set(pred))
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    for g, p in zip(gold, pred, strict=True):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    per: dict[str, dict] = {}
    f1s = []
    for lab in labels:
        prec = tp[lab] / (tp[lab] + fp[lab]) if (tp[lab] + fp[lab]) else 0.0
        rec = tp[lab] / (tp[lab] + fn[lab]) if (tp[lab] + fn[lab]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                    "support": tp[lab] + fn[lab]}
        f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100) * (len(s) - 1)))))
    return float(s[idx])


def bootstrap_ci(values: list[float], *, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 20261217) -> dict | None:
    """对 0/1 或连续分值做 bootstrap 置信区间（百分位法），返回点估计与 95% CI。

    DECISION: 小样本均值不能只报一个数。用固定 seed 的有放回重采样，任何机器
    重跑都得到同一区间；n<10 时区间会很宽，报告里应显式标注样本量。
    """
    import random

    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1)]
    return {"mean": round(sum(values) / n, 4), "n": n,
            "ci95": [round(lo, 4), round(hi, 4)]}


TIMEOUT_MS = 30_000


def aggregate_latency(records: list[dict]) -> dict:
    """延迟双口径：`*_ms` 是全部样本（含超时），`*_clean_ms` 只算非超时样本。

    DECISION: 上游大模型抽风时（实测超时率能到 62%），全量 p95 会被超时样本
    拖到 60s+，延迟维度直接 0 分——但那是外部依赖的问题，不是检索/编排变慢。
    所以另给一套「干净分位数」用于打分，超时率单独当环境可信度信号。
    """
    ms = [r["elapsed_ms"] for r in records if r.get("elapsed_ms")]
    if not ms:
        return {"n": 0}
    clean = [v for v in ms if v <= TIMEOUT_MS]
    out = {
        "n": len(ms),
        "p50_ms": int(pct(ms, 50)),
        "p90_ms": int(pct(ms, 90)),
        "p95_ms": int(pct(ms, 95)),
        "max_ms": int(max(ms)),
        "timeout_rate": round((len(ms) - len(clean)) / len(ms), 4),
        "clean_n": len(clean),
    }
    if clean:
        out["p50_clean_ms"] = int(pct(clean, 50))
        out["p90_clean_ms"] = int(pct(clean, 90))
        out["p95_clean_ms"] = int(pct(clean, 95))
    return out


def stage_breakdown(records: list[dict], keys: tuple[str, ...] = (
        "intent_verify", "retrieve", "rerank", "judge", "answer")) -> dict:
    """从 trace 里估各阶段耗时：优先用事件时间戳 t_ms，退回 data._offset_ms。"""
    out: dict[str, list[int]] = defaultdict(list)
    for r in records:
        evs = [e for e in r.get("events", []) if e.get("event") == "trace"]
        prev = 0
        for e in evs:
            name = (e["data"] or {}).get("span")
            ms = int((e["data"] or {}).get("_offset_ms") or e.get("t_ms") or 0)
            if ms and name:
                out[name].append(max(0, ms - prev))
            if ms:
                prev = ms
    return {k: int(sum(v) / len(v)) for k, v in out.items() if v}


def weighted_composite(metrics: dict[str, float | None], weights: dict[str, float],
                       hard_gates: dict[str, bool] | None = None) -> dict:
    """加权综合分（0-100）。安全硬门槛不过则直接 0 分。

    `metrics` 里值为 None 表示该维度本次没跑（例如 fast 套件不跑生成），
    这类维度从权重中剔除后重新归一，避免「没测=0 分」把综合分压低。
    """
    if hard_gates and any(not ok for ok in hard_gates.values()):
        return {"score": 0.0, "blocked": True,
                "failed_gates": [k for k, v in hard_gates.items() if not v],
                "coverage": {}, "missing_dimensions": []}
    avail = {k: w for k, w in weights.items() if metrics.get(k) is not None}
    missing = [k for k in weights if metrics.get(k) is None]
    total_w = sum(avail.values())
    if total_w <= 0:
        return {"score": 0.0, "blocked": False, "failed_gates": [],
                "coverage": {}, "missing_dimensions": missing}
    weighted = 0.0
    for k, w in avail.items():
        mv = metrics.get(k)
        if mv is not None:
            weighted += float(mv) * w
    score = weighted / total_w
    return {
        "score": round(score * 100, 2),
        "blocked": False,
        "failed_gates": [],
        "coverage": {k: round(w / total_w, 4) for k, w in avail.items()},
        "missing_dimensions": missing,
    }
