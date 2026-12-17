"""评估总入口（P1）：make eval-fast / eval-standard / eval-full。

用法：
  python scripts/run_eval.py --suite fast          # 约 1-2 分钟：意图/路由/检索/安全
  python scripts/run_eval.py --suite standard      # 加 judge + 少量生成（约 10 分钟）
  python scripts/run_eval.py --suite full          # 全量（约 30-45 分钟）
  python scripts/run_eval.py --suite fast --fail-on-regression   # 回归门禁用
产出：
  reports/eval_<ts>.json  机器可读
  reports/eval_latest.json / eval_latest.md  最新一份
  reports/baseline.json   首跑自动成为基线（--update-baseline 可覆盖）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval import report as report_mod  # noqa: E402
from cookrag.eval import suites  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


async def _stability(n: int = 5) -> float:
    """同一条问句跑 3 次，比较意图与来源是否一致（越接近 1 越稳）。"""
    cases = suites.load_rows("golden_retrieval.jsonl")[:n]
    stable = 0
    for c in cases:
        outs = []
        for _ in range(3):
            rec = await suites.run_case(c["query"], session_id=None, user_id="eval-stability")
            outs.append((rec.get("intent", {}).get("type"), rec.get("source")))
        if len(set(outs)) == 1:
            stable += 1
    return round(stable / len(cases), 4) if cases else 0.0


async def _close_resources() -> None:
    from cookrag.llm.client import close_llm
    from cookrag.retrieval.pipeline import close_pipeline

    for closer in (close_pipeline, close_llm):
        try:
            await closer()
        except Exception:  # noqa: BLE001
            pass


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["fast", "standard", "full"], default="fast")
    ap.add_argument("--only", default="",
                    help="逗号分隔：intent,route,retrieval,graph,vision,generation,safety")
    ap.add_argument("--no-verify", action="store_true", help="意图不跑 LLM 复核（省时间）")
    ap.add_argument("--no-llm-judge", action="store_true", help="生成不跑 LLM 忠实性/相关性判定")
    ap.add_argument("--fail-on-regression", action="store_true")
    ap.add_argument("--update-baseline", action="store_true",
                    help="把本次结果覆盖为基线（首次建基线或确认性能变化后使用）")
    ap.add_argument("--tag", default="", help="本次跑测的说明，写进报告索引，如「colbert 通道上线」")
    ap.add_argument("--trigger", default="manual", choices=["manual", "watch", "hook"],
                    help="触发方式，写进 meta.json")
    ap.add_argument("--changed", default="", help="触发本次跑测的改动文件，逗号分隔")
    ap.add_argument("--no-archive", action="store_true",
                    help="只更新 eval_latest，不落 runs/ 归档（调试用）")
    ap.add_argument("--no-baseline", action="store_true",
                    help="诊断/无 LLM 判官的跑测不写入基线，避免污染正式尺子")
    ap.add_argument("--no-vlm", action="store_true",
                    help="只跑 CLIP，不调用 VLM（视觉上游不可用或只想要检索上限时用）")
    ap.add_argument("--no-graph-llm", action="store_true",
                    help="图链接不调用 LLM（词典+向量兜底），避免快模型不可用时逐条超时")
    ap.add_argument("--stable-fast", action="store_true",
                    help="快模型回落到主模型厂商，避开评测期间快模型间歇 5xx")
    ap.add_argument("--no-warmup", action="store_true",
                    help="跳过模型/数据库预热（延迟会包含冷启动，不建议用于对比）")
    args = ap.parse_args()
    started_at = datetime.now()
    t_start = time.perf_counter()
    s = get_settings()
    if args.stable_fast:
        # 评测期间快模型（mimo）会间歇返回「模型服务暂时不可用」，导致 judge 退化、
        # 报告不可信。把 fast 档整体指回主模型厂商，牺牲一点速度换可复现。
        os.environ["LLM_FAST_API_BASE"] = s.llm_main_api_base
        os.environ["LLM_FAST_API_KEY"] = s.llm_main_api_key
        os.environ["LLM_MODEL_FAST"] = s.llm_model_main
        get_settings.cache_clear()
        s = get_settings()
    if args.no_graph_llm:
        # 主检索链路的图链接也要关，否则每条问句仍会为候选实体调一次快模型。
        s.retrieval_cfg.setdefault("graph", {})["link_llm"] = False
    if not args.no_warmup:
        from cookrag.obs.warmup import warmup_all
        print("warmup: loading retrieval models / db connections ...", flush=True)
        print("warmup:", await warmup_all(verbose=True), flush=True)
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    def want(name: str) -> bool:
        return not only or name in only

    m: dict = {}
    if want("intent"):
        verify = args.suite != "fast" and not args.no_verify
        limit = 152 if args.suite == "full" else (60 if args.suite == "standard" else 40)
        m["intent"] = await suites.run_intent(limit=limit, verify=verify)
    if want("route"):
        limit = 80 if args.suite == "full" else (40 if args.suite == "standard" else 30)
        m["route"] = await suites.run_route(limit=limit)
    if want("retrieval"):
        use_judge = args.suite != "fast" and not args.no_llm_judge
        limit = 118 if args.suite == "full" else (40 if args.suite == "standard" else 30)
        m["retrieval"] = await suites.run_retrieval(limit=limit, use_judge=use_judge)
    if want("graph"):
        from cookrag.eval.graph import run_graph

        limit = 60 if args.suite == "full" else (40 if args.suite == "standard" else 20)
        m["graph"] = await run_graph(limit=limit,
                                     use_llm_link=(args.suite == "full" and not s.offline_mode
                                      and not args.no_graph_llm),
                                     ablation=(args.suite in ("standard", "full")))
    if want("vision") and args.suite != "fast":
        from cookrag.eval.vision import run_vision

        limit = 60 if args.suite == "standard" else 174
        # e2e 真调 VLM：standard 用 20 条控时间，full 跑满 58 条让分数有统计意义
        m["vision"] = await run_vision(limit=limit, use_vlm=not args.no_vlm,
                                       e2e_limit=20 if args.suite == "standard" else 58)
    if want("generation") and args.suite != "fast":
        limit = 46 if args.suite == "full" else 8
        m["generation"] = await suites.run_generation(
            limit=limit, llm_judge=(not args.no_llm_judge))
        # 成本维度复用生成套件的模型调用统计（同一批样本）
        m["cost"] = {"avg_llm_calls": (m["generation"].get("llm_calls") or {}).get("avg")}
    if want("safety"):
        m["safety"] = suites.run_safety()
    if args.suite == "full" and want("stability"):
        m["stability"] = await _stability(5)

    out_dir = REPO / "reports"
    baseline_path = out_dir / "baseline.json"
    raw = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    # 基线按套件分开存：fast 的上限是「冒烟」，standard 带生成/延迟，两者分数不可比，
    # 用同一份基线会互相冤枉（fast 100 分会让 standard 永远「回退」）。
    raw_suites = raw.get("suites")
    suites_map: dict = raw_suites if isinstance(raw_suites, dict) else {}
    if not suites_map and raw.get("suite"):
        suites_map[raw["suite"]] = raw
    baseline = suites_map.get(args.suite)
    # 口径变了（权重/延迟双轨/视觉双口径）之后，旧基线分数和新分数不是同一把尺子，
    # 拿它算 delta 会得出假回退。用 schema 标记口径版本，不一致就只重算不比较。
    schema = report_mod.SCHEMA_VERSION
    if baseline is not None and baseline.get("schema") != schema:
        print(f"[SKIP] 基线口径为 v{baseline.get('schema')}，当前 v{schema}，本轮不与旧基线比较")
        baseline = None
    rep = report_mod.build(args.suite, m)
    prev_score = ((baseline or {}).get("composite") or {}).get("score")
    env_reliable = (rep.get("env") or {}).get("reliable") is not False
    if prev_score is not None and env_reliable:
        rep["baseline_score"] = prev_score
        rep["delta"] = round(rep["composite"]["score"] - prev_score, 2)
    elif (baseline or {}).get("partial") or (
            not env_reliable and baseline is not None):
        # 部分基线：综合分不可比（generation/latency 被上游拖累），但本地算的
        # 那些维度（检索/意图/路由/图/视觉/判官）仍可比，逐维度给个 delta
        dd = report_mod.compare_dimensions(rep.get("scores") or {},
                                           (baseline or {}).get("scores") or {})
        if dd:
            rep["dim_delta"] = dd
            print("[PARTIAL] 与部分基线同维度对比：" + "、".join(
                f"{k}{v['delta']:+.3f}" for k, v in dd.items()))

    markdown = report_mod.render_markdown(rep, baseline)
    report_mod.save_latest(rep, baseline, out_dir)
    # 基线更新策略：
    # - 环境可信 -> 写完整基线（含综合分），这是唯一的「正式尺子」
    # - 环境不可信且有完整基线 -> 什么都不写，别把抽风那轮固化成基准
    # - 环境不可信且没有完整基线 -> 写「部分基线」（只锁不依赖上游的维度），
    #   至少让检索/意图/路由这些能纵向比，不用一直空等上游恢复
    if args.no_baseline:
        print("[SKIP] --no-baseline：本次不写入/不覆盖基线")
    elif env_reliable:
        has_full = bool((baseline or {}).get("composite", {}).get("score")) and not (baseline or {}).get("partial")
        if args.update_baseline or not has_full:
            suites_map[args.suite] = rep
            baseline_path.write_text(json.dumps({"suites": suites_map}, ensure_ascii=False,
                                                 indent=2), encoding="utf-8")
            print(f"[BASE] 已写入 {args.suite} 完整基线（S={rep['composite']['score']}）")
        else:
            print(f"[HOLD] 已有完整基线 S={prev_score}，本次不覆盖（要换基线加 --update-baseline）")
    elif not (baseline or {}).get("composite", {}).get("score"):
        # 部分基线也不能每轮刷：刷了 delta 就恒为 0，等于没有对比
        if baseline is not None and not args.update_baseline:
            print(f"[HOLD] 已有部分基线（{len((baseline or {}).get('scores') or {})} 个维度），"
                  f"本次不覆盖（要换加 --update-baseline）")
        else:
            suites_map[args.suite] = {
                "schema": schema, "suite": args.suite, "partial": True,
                "generated_at": rep["generated_at"],
                "scores": rep.get("scores"), "metric_values": rep.get("metrics"),
                "note": "环境不可信，仅锁定不依赖上游的维度；综合分留空，等可信轮次补全",
            }
            baseline_path.write_text(json.dumps({"suites": suites_map}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
            print(f"[BASE] 环境不可信，已写入 {args.suite} 部分基线"
                  f"（{len(rep.get('scores') or {})} 个维度）")
    else:
        print(f"[SKIP] 环境不可信（{rep['env'].get('reason')}）且已有完整基线，本次不写入")

    # ---- 归档：一次跑测一个目录，带序号与元数据 ----
    changed = [x.strip() for x in (args.changed or "").split(",") if x.strip()]
    meta = None
    if not args.no_archive:
        from cookrag.eval.archive import Archiver
        archiver = Archiver(out_dir / "eval", repo=REPO)
        meta = archiver.create_run(
            report=rep, markdown=markdown, suite=args.suite, tag=args.tag,
            trigger=args.trigger, changed_files=changed,
            started_at=started_at, duration_s=time.perf_counter() - t_start,
            env={"offline_mode": s.offline_mode,
                 "llm_model_main": s.llm_model_main,
                 "llm_model_fast": s.llm_model_fast,
                 "verify": not args.no_verify,
                 "llm_judge": not args.no_llm_judge,
                 "stable_fast": args.stable_fast,
                 "no_vlm": args.no_vlm,
                 "no_graph_llm": args.no_graph_llm,
                 "only": sorted(only)})

    print(json.dumps({
        "suite": args.suite,
        "offline_mode": s.offline_mode,
        "composite": rep["composite"],
        "scores": rep["scores"],
        "env": rep.get("env"),
        "quality_gates": rep.get("quality_gates"),
        "baseline_score": rep.get("baseline_score"),
        "delta": rep.get("delta"),
        "run_id": (meta or {}).get("run_id"),
        "gate": (meta or {}).get("gate"),
        "report": (meta or {}).get("report_dir") or str(out_dir / "eval_latest.md"),
    }, ensure_ascii=False, indent=2))

    if (rep.get("env") or {}).get("reliable") is False:
        print(f"[DEGRADED] 环境不可信（{rep['env'].get('reason')}），本轮不参与门禁判定")
        await _close_resources()
        return 0
    if args.fail_on_regression and rep.get("delta") is not None and rep["delta"] < -2.0:
        print(f"[FAIL] 综合分较基线下降 {rep['delta']}（> 2 分），阻断")
        await _close_resources()
        return 1
    if rep["composite"]["blocked"]:
        print("[FAIL] 安全硬门槛未通过：", rep["composite"]["failed_gates"])
        await _close_resources()
        return 1
    await _close_resources()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
