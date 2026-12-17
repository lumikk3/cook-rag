"""评估口径：延迟双轨、环境可信度、视觉双口径（2026-12-15）。

这些口径是用来「让评估系统在坏环境下仍然可信」的，写死几条边界防止以后被改坏。
"""
from cookrag.eval import report as R


def _gen(lat: dict) -> dict:
    return {"generation": {"latency": lat}, "vision": {}}


def test_env_reliable_when_timeouts_are_rare():
    env = R.env_status(_gen({"n": 8, "timeout_rate": 0.125, "clean_n": 7, "p95_clean_ms": 32000}))
    assert env["reliable"] is True


def test_env_unreliable_on_high_timeout_rate():
    env = R.env_status(_gen({"n": 8, "timeout_rate": 0.625, "clean_n": 3, "p95_clean_ms": 20000}))
    assert env["reliable"] is False
    assert "超时率" in env["reason"]


def test_env_unreliable_when_clean_samples_too_few():
    env = R.env_status(_gen({"n": 8, "timeout_rate": 0.0, "clean_n": 2, "p95_clean_ms": 20000}))
    assert env["reliable"] is False


def test_latency_scores_on_clean_percentile():
    lat = {"n": 8, "timeout_rate": 0.0, "clean_n": 8,
           "p95_ms": 90000, "p95_clean_ms": 28000}
    assert R._latency_score(lat) == 1.0


def test_latency_not_scored_when_env_unreliable():
    lat = {"n": 8, "timeout_rate": 0.625, "clean_n": 3, "p95_clean_ms": 28000}
    assert R._latency_score(lat) is None


def test_full_timeout_does_not_zero_the_composite():
    """62% 超时的旧数据：延迟被剔除，综合分仍按其余维度归一，不再是 0 分。"""
    m = {
        "generation": {"latency": {"n": 8, "timeout_rate": 0.625, "clean_n": 3,
                                   "p95_ms": 60000, "p95_clean_ms": 30000},
                       "faithfulness": 0.9, "relevance": 0.9, "citation_precision": 1.0,
                       "refusal_accuracy": 1.0, "web_label_compliance": 1.0},
        "retrieval": {"recall_at_5": 1.0, "recall_at_10": 1.0, "mrr": 1.0,
                      "no_answer_correct": 1.0, "ndcg_at_10": 1.0},
        "intent": {"accuracy": 1.0, "macro_f1": 1.0, "unclear_rate": 0.0},
        "route": {"accuracy": 1.0, "over_route_rate": 0.0},
        "vision": {},
        "graph": {},
        "safety": {"pii_leak_rate": 0.0, "injection_recall": 1.0, "false_block_rate": 0.0},
    }
    rep = R.build("standard", m)
    assert rep["scores"]["latency"] is None
    assert "latency" in rep["composite"]["missing_dimensions"]
    assert rep["composite"]["score"] > 90


def test_vision_blends_clip_and_e2e():
    m = {"vision": {"top1_accuracy": 0.41, "top3_accuracy": 0.53, "hard_wrong_rate": 0.125,
                    "e2e": {"top1_accuracy": 1.0, "top3_accuracy": 1.0}}}
    with_e2e = R.dimension_scores(m)["vision"]
    m["vision"].pop("e2e")
    clip_only = R.dimension_scores(m)["vision"]
    assert with_e2e > clip_only
    assert 0.0 <= clip_only <= 1.0


def test_vision_hard_wrong_score_uses_e2e_rate():
    """质量门用 e2e 硬答率，分数也必须用同一口径，否则门过了分还按 CLIP 扣。"""
    clip_bad = {"top1_accuracy": 0.41, "top3_accuracy": 0.53,
                "hard_wrong_rate": 0.50,
                "e2e": {"top1_accuracy": 0.45, "top3_accuracy": 0.6,
                        "hard_wrong_rate": 0.05}}
    e2e_bad = {"top1_accuracy": 0.41, "top3_accuracy": 0.53,
               "hard_wrong_rate": 0.0,
               "e2e": {"top1_accuracy": 0.45, "top3_accuracy": 0.6,
                       "hard_wrong_rate": 0.50}}
    assert R.dimension_scores({"vision": clip_bad})["vision"] > \
        R.dimension_scores({"vision": e2e_bad})["vision"]


def test_vision_hard_wrong_is_a_quality_gate():
    ok = R.quality_gates({"vision": {"hard_wrong_rate": 0.125}})
    good = R.quality_gates({"vision": {"hard_wrong_rate": 0.05}})
    assert ok["vision_hard_wrong"] is False
    assert good["vision_hard_wrong"] is True
def test_vision_high_precision_counts_when_available():
    """「敢答时准不准」要能拉动分数：高置信精度差 -> vision 分更低。"""
    base = {"top1_accuracy": 0.41, "top3_accuracy": 0.53, "hard_wrong_rate": 0.0,
            "e2e": {"top1_accuracy": 0.3, "top3_accuracy": 0.5, "high_precision": 0.95}}
    bad = {"top1_accuracy": 0.41, "top3_accuracy": 0.53, "hard_wrong_rate": 0.0,
           "e2e": {"top1_accuracy": 0.3, "top3_accuracy": 0.5, "high_precision": 0.4}}
    assert R.dimension_scores({"vision": base})["vision"] > \
        R.dimension_scores({"vision": bad})["vision"]


def test_dish_match_bridges_two_id_formats():
    """图库两段式 vs 菜谱三段式：不兼容会把 e2e 准确率压成 0（真实踩过）。"""
    from cookrag.eval.vision import _dish_match

    assert _dish_match("aquatic/清蒸鲈鱼/清蒸鲈鱼", "aquatic/清蒸鲈鱼")
    assert _dish_match("aquatic/清蒸鲈鱼", "aquatic/清蒸鲈鱼")
    assert not _dish_match("aquatic/糖醋鲤鱼/糖醋鲤鱼", "aquatic/清蒸鲈鱼")
    assert not _dish_match(None, "aquatic/清蒸鲈鱼")

def test_compare_dimensions_skips_upstream_dependent():
    """部分基线只比本地算的维度：generation/latency 会被上游拖累，必须跳过。"""
    prev = {"generation": 0.9, "retrieval": 0.95, "latency": 0.8, "intent": 1.0, "route": None}
    cur = {"generation": 0.5, "retrieval": 0.98, "latency": None, "intent": 1.0}
    dd = R.compare_dimensions(cur, prev)
    assert set(dd) == {"retrieval", "intent"}
    assert abs(dd["retrieval"]["delta"] - 0.03) < 1e-9


def test_partial_baseline_renders_dim_delta_line():
    m = {"vision": {"top1_accuracy": 0.4, "top3_accuracy": 0.5},
         "safety": {"pii_leak_rate": 0.0, "injection_recall": 1.0, "false_block_rate": 0.0}}
    rep = R.build("fast", m)
    rep["dim_delta"] = {"retrieval": {"prev": 1.0, "now": 1.0, "delta": 0.0}}
    md = R.render_markdown(rep)
    assert "与部分基线的同维度对比" in md
