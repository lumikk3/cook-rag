"""视觉检索评估（方案 8.2）：留一图 top1/top3、错误硬答率、CLIP 延迟、覆盖率。

留一图（leave-one-out）：query 用该菜的成品图，检索时把这条 query 图自己剔除，
所以「top1 正确」不能靠自匹配混过去。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..common.logging import get_logger
from ..settings import REPO_ROOT, get_settings

log = get_logger("eval.vision")

DATA_NAME = "golden_vision.jsonl"


def _load() -> list[dict]:
    from .suites import load_rows

    return load_rows(DATA_NAME)


def _dish_match(a: str | None, b: str | None) -> bool:
    """两套 dish_id 格式要对齐才能比。

    图库/评估集用的是「品类/菜目录」两段式（`aquatic/清蒸鲈鱼`），
    而 `understand_image` 经 `_resolve_dish` 映射后返回菜谱 key，是
    「品类/菜目录/菜名」三段式（`aquatic/清蒸鲈鱼/清蒸鲈鱼`）。直接 `==`
    会得到 0 命中，把 e2e 准确率压成 0、错误硬答率抬成 1.0（曾经踩过）。
    """
    if not a or not b:
        return False
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 1)


def _corpus_root() -> Path:
    raw = get_settings().corpus_local_path
    p = Path(raw) if raw else Path("E:/项目二/HowToCook")
    return p if p.is_absolute() else REPO_ROOT / p


async def run_vision(limit: int | None = None, use_vlm: bool = False,
                     e2e_limit: int | None = None) -> dict:
    """`top1/top3` 是纯 CLIP 的检索上限，`e2e` 才是用户视角（CLIP 粗筛 + VLM 定论）。

    DECISION: 只报纯 CLIP 会低估产品（0.41 看着像不能用），只报 hybrid 又会虚高
    （20 条小样本、且默认只在高档才答）。所以两套都报、分别给权重，
    并由 `hard_wrong_rate` 这个质量门兜住「错还硬答」。
    """
    from ..vision.encoder import get_encoder
    from ..vision.indexer import ImageVectorStore

    cases = _load()
    if limit:
        cases = cases[:limit]
    enc = get_encoder()
    if not enc.available:
        return {"n": 0, "note": "CLIP 权重缺失，视觉评估未执行", "available": False}

    store = ImageVectorStore()
    if store.count() == 0:
        return {"n": 0, "note": "图片索引为空，先跑 scripts/build_vision_index.py --index",
                "available": False}

    corpus = _corpus_root()
    # 预热一次：首张要加载权重（十几秒），算进延迟会把 p95 拖成假数字
    try:
        first = cases[0]
        fp = corpus / first["rel_path"]
        if fp.is_file():
            enc.encode_image(str(fp))
    except Exception:  # noqa: BLE001
        pass
    top1 = top3 = n = 0
    hard_wrong = hard_n = 0
    lat: list[float] = []
    failures: list[dict] = []

    for c in cases:
        path = corpus / c["rel_path"]
        if not path.is_file():
            continue
        n += 1
        t0 = time.perf_counter()
        vec = enc.encode_image(str(path))
        hits = store.search(vec, top_k=20)
        lat.append((time.perf_counter() - t0) * 1000)
        # 留一图：剔掉自己，再按菜聚合（与线上 understand 用同一套口径）
        hits = [h for h in hits if h.get("image_id") != c["image_id"]]
        groups: dict[str, list[float]] = {}
        best: dict[str, dict] = {}
        for h in hits:
            did = h.get("dish_id")
            if not did:
                continue
            groups.setdefault(did, []).append(float(h.get("score") or 0))
            best.setdefault(did, h)
        ranked = []
        for did, scores in groups.items():
            scores.sort(reverse=True)
            agg = scores[0] if len(scores) == 1 else 0.7 * scores[0] + 0.3 * scores[1]
            ranked.append((did, agg, best[did].get("score")))
        ranked.sort(key=lambda x: -x[1])
        seen = [d for d, _a, _s in ranked]
        gold = c["gold_dish"]
        if seen[:1] == [gold]:
            top1 += 1
        if gold in seen[:3]:
            top3 += 1
        # 错误硬答：聚合分仍高于高档阈值但认错
        cfg = get_settings().vision_cfg.get("vision", {})
        if ranked and ranked[0][1] >= float(cfg.get("confidence_high", 0.92)):
            hard_n += 1
            if ranked[0][0] != gold:
                hard_wrong += 1
                failures.append({"query": c["rel_path"], "stage": "vision_top1",
                                 "detail": f"高置信认错：{ranked[0][0]}"})
        elif gold not in seen[:3]:
            failures.append({"query": c["rel_path"], "stage": "vision_top3",
                             "detail": f"top3 未含 {gold}"})

    if use_vlm:
        # 双路融合（CLIP + VLM）：用户视角的「传张图能不能答对」
        cap = e2e_limit or min(len(cases), 20)
        hyb_cases = cases[:min(len(cases), cap)]
        hyb1 = hyb3 = hn = hw = vlm_n = hi_n = hi_ok = vlm_fail = 0
        for c in hyb_cases:
            path = corpus / c["rel_path"]
            if not path.is_file():
                continue
            try:
                from ..vision.understand import understand_image

                vr = await understand_image(str(path),
                                            exclude_image_ids={c["image_id"]})
            except Exception as exc:  # noqa: BLE001
                failures.append({"query": c["rel_path"], "stage": "vision_vlm",
                                 "detail": f"VLM 路径失败 {str(exc)[:60]}"})
                continue
            names = [x.get("dish_id") for x in vr.dish_candidates]
            # method 实际取值是 clip|hybrid|none，用子串 "vlm" 永远匹配不到 hybrid，
            # 会把「VLM 用上了」误报成 0。以是否拿到 VLM 结果为准。
            if vr.vlm or (vr.method or "") in ("hybrid", "vlm"):
                vlm_n += 1
            if vr.vlm_failed:
                vlm_fail += 1
            hn += 1
            top1_ok = bool(names) and _dish_match(names[0], c["gold_dish"])
            if vr.tier == "high":
                # 「敢答的时候准不准」：高置信档的覆盖与精度，决定能不能放心直接出菜谱
                hi_n += 1
                if top1_ok:
                    hi_ok += 1
            if top1_ok:
                hyb1 += 1
            elif vr.tier == "high":
                # 端到端也照样会「高置信认错」，这是伤害最大的那类
                hw += 1
            if any(_dish_match(d, c["gold_dish"]) for d in names[:3]):
                hyb3 += 1
        out_hyb = {"n": hn,
                   "top1_accuracy": round(hyb1 / hn, 4) if hn else None,
                   "top3_accuracy": round(hyb3 / hn, 4) if hn else None,
                   "hard_wrong_rate": round(hw / hn, 4) if hn else None,
                   "vlm_used_n": vlm_n,
                   "vlm_failed_n": vlm_fail,
                   "high_rate": round(hi_n / hn, 4) if hn else None,
                   "high_precision": round(hi_ok / hi_n, 4) if hi_n else None}
    else:
        out_hyb = None

    notes = ["top1/top3 是纯 CLIP 口径（检索上限）；e2e 是 CLIP+VLM 端到端（用户视角）",
             "负样本（非菜品图）语料里没有，非食物拒答率本轮未测",
             "食材 P/R/F1 需要人工标注图，本轮未测（gold_ingredients 为菜谱代理标签）"]
    if out_hyb and out_hyb["n"] == 0:
        notes.append("e2e 用例全部失败，未产生有效样本")
    elif out_hyb and out_hyb["vlm_used_n"] == 0:
        if out_hyb["vlm_failed_n"]:
            notes.append(f"VLM 调用失败 {vlm_fail}/{hn} 次，e2e 实为纯 CLIP 口径，"
                         "不代表双路融合能力，排查上游多模态服务后再看此分")
        else:
            notes.append("全部图片都落在 CLIP 高置信档，本次未触发 VLM 校验")
    return {
        "n": n,
        "available": True,
        "top1_accuracy": round(top1 / n, 4) if n else None,
        "top3_accuracy": round(top3 / n, 4) if n else None,
        "e2e": out_hyb,
        "hybrid": out_hyb,   # 旧报告字段名，保持可读
        "hard_wrong_rate": (round(hard_wrong / hard_n, 4) if hard_n else None),
        "hard_wrong_n": hard_n,
        "clip_p50_ms": round(sorted(lat)[len(lat) // 2], 1) if lat else None,
        "clip_p95_ms": _p95(lat),
        "coverage": _coverage(),
        "gallery": store.count(),
        "notes": notes,
        "failures": failures[:12],
    }


def _coverage() -> str:
    """有图的菜 / 全库菜：UI 与文档都要明示覆盖范围（方案 6.2）。"""
    recipes = REPO_ROOT / "data/processed/recipes.jsonl"
    if not recipes.is_file():
        return "unknown"
    total = sum(1 for line in recipes.open(encoding="utf-8") if line.strip())
    with_img = len({json.loads(line)["dish_id"]
                    for line in (REPO_ROOT / "data/processed/images.jsonl").open(encoding="utf-8")
                    if line.strip()}) if (REPO_ROOT / "data/processed/images.jsonl").is_file() else 0
    return f"{with_img}/{total}"
