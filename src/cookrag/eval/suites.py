"""各维度评估套件：意图 / 路由 / 检索 / 准入 judge / 生成 / 安全 / 延迟。

每个套件返回 dict，字段直接进报告；失败样本单独收集，报告里按 failure_stage 聚类。
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ..agentic.judge import judge
from ..agentic.router import complexity, plan_channels
from ..common.logging import get_logger
from ..intent.classifier import IntentRouter, _extract_entities, _load_dish_names, classify_rule
from ..intent.fasttext_model import predict
from ..intent.lexicon import infer_categories
from ..security.guard import guard_input, redact_pii
from ..settings import get_settings
from ..tools.recipe import SearchRecipesTool, _load_recipes
from ..tools.registry import make_filters
from . import metrics
from .harness import run_case

log = get_logger("eval")

DATA = get_settings().data_dir / "eval"


def load_rows(name: str) -> list[dict]:
    path = DATA / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _stratified(rows: list[dict], limit: int | None, key: str) -> list[dict]:
    """按类别轮转取样，保证 limit 截断后每类都有代表。

    直接用 rows[:limit] 会按文件顺序切片，负样本/稀有类别全被切掉，
    指标就会出现「召回 1.0、拒答 0.0」这种自欺欺人的结果。
    """
    if not limit or limit >= len(rows):
        return rows
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get(key, "other")), []).append(r)
    out: list[dict] = []
    i = 0
    while len(out) < limit:
        progressed = False
        for g in groups.values():
            if i < len(g):
                out.append(g[i])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        i += 1
    return out


# ---------------- 意图 ----------------
async def run_intent(limit: int | None = None, verify: bool = True) -> dict:
    cases = _stratified(load_rows("golden_intent_test.jsonl"), limit, "label")
    router = IntentRouter()
    gold, pred = [], []
    unclear = 0
    attempts = 0
    failures: list[dict] = []

    if verify:
        for c in cases:
            r = await router.route(c["query"])
            p = "out_of_scope" if r.unclear else r.type.value
            gold.append(c["label"])
            pred.append(p)
            unclear += int(r.unclear)
            attempts += r.attempts
            if p != c["label"]:
                failures.append({"query": c["query"], "gold": c["label"], "pred": p,
                                 "source": r.source, "attempts": r.attempts})
    else:
        # verify=False 仍然走真实路由器（screen → FastText → 规则优先级），只是免掉 LLM 复核；
        # 直接调 predict()+classify_rule() 会绕过优先级逻辑，测出来的是「不存在的实现」。
        for c in cases:
            r = await router.route(c["query"], verify=False)
            p = "out_of_scope" if r.unclear else r.type.value
            gold.append(c["label"])
            pred.append(p)
            if p != c["label"]:
                failures.append({"query": c["query"], "gold": c["label"], "pred": p,
                                 "source": r.source})

    acc = sum(1 for g, p in zip(gold, pred, strict=True) if g == p) / len(gold) if gold else 0.0
    f1, per = metrics.macro_f1(gold, pred)
    return {
        "n": len(gold),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "per_class": per,
        "unclear_rate": round(unclear / len(gold), 4) if gold else 0.0,
        "avg_attempts": round(attempts / len(gold), 2) if gold else 0.0,
        "verify": verify,
        "failures": failures[:12],
    }


# ---------------- 路由 ----------------
async def run_route(limit: int | None = None) -> dict:
    cases = _stratified(load_rows("golden_route.jsonl"), limit, "expected")
    names = _load_dish_names()
    router = IntentRouter()
    ok = 0
    over = 0
    need_cb = got_cb = 0
    false_cb = 0
    failures: list[dict] = []
    for c in cases:
        ent = _extract_entities(c["query"], names)
        cats = infer_categories(c["query"])
        f = make_filters(ent, cats)
        r = await router.route(c["query"], verify=False)
        intent = "out_of_scope" if r.unclear else r.type.value
        ent_r = r.entities
        n_con = sum(1 for v in (bool(ent_r.ingredients), bool(ent_r.exclusions),
                                ent_r.servings is not None, ent_r.time_limit is not None,
                                bool(ent_r.flavor)) if v)
        c_score, _ = complexity(c["query"], conf=r.confidence, constraints=n_con)
        plan = plan_channels(intent, uncertain=bool(r.confidence < 0.55 or r.unclear),
                             has_dish=bool(r.entities.dish_name),
                             has_ingredients=bool(f.include_ingredients),
                             has_entities=bool(f.include_ingredients or f.tools),
                             complexity_score=c_score, query=c["query"])
        sim = metrics.jaccard(plan.channels, c["expected"])
        if sim >= 0.8:
            ok += 1
        else:
            failures.append({"query": c["query"], "expected": c["expected"],
                             "actual": plan.channels, "intent": intent})
        if len(plan.channels) > len(c["expected"]):
            over += 1
        # 词级晚交互（colbert）开关是否正确：该加时加上、不该加时不加
        if "colbert" in c["expected"]:
            need_cb += 1
            if "colbert" in plan.channels:
                got_cb += 1
        elif "colbert" in plan.channels:
            false_cb += 1
    return {
        "n": len(cases),
        "accuracy": round(ok / len(cases), 4) if cases else 0.0,
        "over_route_rate": round(over / len(cases), 4) if cases else 0.0,
        "colbert_need": need_cb,
        "colbert_recall": round(got_cb / need_cb, 4) if need_cb else None,
        "colbert_false_on": round(false_cb / len(cases), 4) if cases else 0.0,
        "failures": failures[:12],
    }


# ---------------- 检索 + 准入 ----------------
_META_CACHE: dict[str, dict] | None = None


def _recipe_meta() -> dict[str, dict]:
    """dish_id → {name, category, ingredients 文本}，按样本判据反复查，缓存一份。"""
    global _META_CACHE
    if _META_CACHE is not None:
        return _META_CACHE
    out: dict[str, dict] = {}
    for did, r in _load_recipes().items():
        ings = " ".join(f"{i.get('name', '')} {i.get('raw', '')}"
                        for i in (r.get("ingredients") or []))
        out[did] = {"name": r.get("display_name") or did,
                    "category": list(r.get("category") or []),
                    "ingredients": ings}
    _META_CACHE = out
    return out


def _candidates_for(dish_ids: list[str], limit: int = 8) -> list[dict]:
    recipes = _load_recipes()
    out = []
    for did in dish_ids[:limit]:
        r = recipes.get(did)
        if not r:
            continue
        out.append({"id": did, "name": r.get("display_name"), "category": r.get("category"),
                    "time": r.get("time_minutes"), "difficulty": r.get("difficulty"),
                    "ingredients": [i.get("name") for i in (r.get("ingredients") or [])][:5],
                    "steps": [s.get("action") for s in (r.get("steps") or [])][:2]})
    return out


_SCENARIO_ING = re.compile(r"有([^，,。；;]{2,20}?)[，,]\s*想做个什么菜")
_ING_SPLIT = re.compile(r"[和与、跟及]")


def _retrieval_hit(case: dict, ranked: list[str], meta: dict[str, dict], *, k: int) -> bool:
    """「检索成功」的判定随样本类型变化，而不是一律按精确菜名比对。

    - explicit：菜名点杀，要求 gold_id 出现在前 k；
    - scenario：「我有牛肉和豆芽能做什么」——只要前 k 里有菜用到了这些食材就算成功，
      要求命中某个具体菜名是不合理的历史包袱；
    - abstract：「想吃有肉的硬菜」——只要前 k 里多数落在目标类目就算成功。
    """
    top = ranked[:k]
    if not top:
        return False
    kind = case.get("kind", "explicit")
    if kind == "abstract":
        raw_cat = case.get("category")
        cats = set([raw_cat] if isinstance(raw_cat, str) else (raw_cat or []))
        if not cats:
            cats = set(infer_categories(case["query"]))
        if not cats:
            return bool(set(case["gold_ids"]) & set(top))
        in_cat = [d for d in top if cats & set(meta.get(d, {}).get("category") or [])]
        return len(in_cat) >= min(3, len(top))
    if kind == "scenario":
        m = _SCENARIO_ING.search(case["query"])
        ings = [x.strip() for x in _ING_SPLIT.split(m.group(1))] if m else []
        ings = [x for x in ings if 1 <= len(x) <= 6]
        if ings:
            for d in top:
                text = meta.get(d, {}).get("ingredients", "")
                if any(i in text for i in ings):
                    return True
            return False
        return bool(set(case["gold_ids"]) & set(top))
    return bool(set(case["gold_ids"]) & set(top))


async def run_retrieval(limit: int | None = None, use_judge: bool = True,
                        top_k: int = 10) -> dict:
    cases = _stratified(load_rows("golden_retrieval.jsonl"), limit, "kind")
    names = _load_dish_names()
    tool = SearchRecipesTool()
    meta = _recipe_meta()
    s5, s10, p5, mrr, ndcg = [], [], [], [], []
    gold_r5: list[float] = []
    knowledge_hits: list[float] = []
    neg_ok = 0
    neg_n = 0
    judge_tp = judge_fp = judge_fn = judge_tn = 0
    failures: list[dict] = []

    for c in cases:
        ent = _extract_entities(c["query"], names)
        cats = infer_categories(c["query"])
        f = make_filters(ent, cats)
        label, conf, margin, _ = predict(c["query"])
        intent = label or classify_rule(c["query"], names).type.value
        n_con = sum(1 for v in (bool(ent.ingredients), bool(ent.exclusions),
                                ent.servings is not None, ent.time_limit is not None,
                                bool(ent.flavor)) if v)
        c_score, _ = complexity(c["query"], conf=conf, constraints=n_con)
        plan = plan_channels(intent, uncertain=bool(conf < 0.55 or margin < 0.15),
                             has_dish=bool(ent.dish_name),
                             has_ingredients=bool(f.include_ingredients),
                             has_entities=bool(f.include_ingredients or f.tools),
                             complexity_score=c_score, query=c["query"])
        res = await tool.run(c["query"], filters=f, top_k=top_k,
                             include_knowledge=(intent == "knowledge_query"
                                                or c.get("kind") == "knowledge"),
                             channels=plan.channels)
        ranked = [d["dish_id"] for d in (res.data or [])]
        gold = c["gold_ids"]
        if c["answerable"]:
            # 召回类指标只在「有答案」的样本上算；负样本混进来会把精度指标稀释掉
            hit5 = _retrieval_hit(c, ranked, meta, k=5)
            s5.append(1.0 if hit5 else 0.0)
            if c.get("kind") == "knowledge":
                knowledge_hits.append(1.0 if hit5 else 0.0)
            s10.append(1.0 if _retrieval_hit(c, ranked, meta, k=10) else 0.0)
            # 判据命中的菜作为「相关集合」，并接入 metrics 纯函数（与报告口径统一）
            matched5 = [d for d in ranked[:5] if _retrieval_hit(c, [d], meta, k=1)]
            p5.append(metrics.precision_at_k(matched5, ranked[:5], 5))
            # MRR / nDCG 也按样本自己的判据算「相关菜排得靠不靠前」，
            # 用精确 gold_ids 去评「想吃有肉的硬菜」这种开放问句只会得到无意义的低分
            matched10 = [d for d in ranked[:10] if _retrieval_hit(c, [d], meta, k=1)]
            mrr.append(metrics.reciprocal_rank(matched10, ranked, k=10))
            # DECISION: nDCG 必须拿**完整相关集**当 gold，不能只传首命中那一条——
            # 旧写法 `[ranked[rank-1]]` 让 IDCG 恒为 1，nDCG 退化成 1/log2(首命中位次)，
            # 「第 1 个相关菜之后排得多好」完全不进分。matched10 是 top10 内被判据
            # 认定相关的全集（explicit 时即 gold_ids ∩ top10，scenario/abstract 时
            # 是按食材/类目判出来的全部相关菜），与 k=10 口径一致；gold_ids 列表
            # 仍留给 gold_recall_at_5（显式菜名那条的召回）。
            ndcg.append(metrics.ndcg_at_k(matched10, ranked, k=10) if matched10 else 0.0)
            if c.get("kind", "explicit") == "explicit":
                gold_r5.append(metrics.recall_at_k(gold, ranked, 5))
            if not hit5:
                failures.append({"query": c["query"], "stage": "retrieve",
                                 "kind": c.get("kind"),
                                 "detail": f"前5未满足判据：{[meta.get(d, {}).get('name', d) for d in ranked[:3]]}"})
        if not c["answerable"]:
            if use_judge:
                neg_n += 1
                # 检索层永远会凑够候选交给 judge，所以「该拒答」只能由 judge 判，
                # 不能用「召回为空」来衡量，否则这条指标永远为 0。
                verdict = await judge(c["query"], _candidates_for(ranked),
                                      constraints={"category": cats},
                                      expected_category=cats, offline=False)
                if verdict.usable:
                    judge_fp += 1
                    failures.append({"query": c["query"], "stage": "judge",
                                     "detail": "负样本被放行"})
                else:
                    judge_tn += 1
                    neg_ok += 1
        elif use_judge:
            verdict = await judge(c["query"], _candidates_for(ranked),
                                  constraints={"category": cats},
                                  expected_category=cats, offline=False)
            if verdict.usable:
                judge_tp += 1
            else:
                judge_fn += 1
                failures.append({"query": c["query"], "stage": "judge",
                                 "detail": f"误拦:{verdict.cause}"})

    out: dict[str, Any] = {
        "n": len(cases),
        "recall_at_5": round(sum(s5) / len(s5), 4) if s5 else None,
        "recall_at_10": round(sum(s10) / len(s10), 4) if s10 else None,
        "precision_at_5": round(sum(p5) / len(p5), 4) if p5 else None,
        "gold_recall_at_5": round(sum(gold_r5) / len(gold_r5), 4) if gold_r5 else None,
        "knowledge_recall_at_5": (round(sum(knowledge_hits) / len(knowledge_hits), 4)
                                 if knowledge_hits else None),
        "knowledge_n": len(knowledge_hits),
        "mrr": round(sum(mrr) / len(mrr), 4) if mrr else None,
        "ndcg_at_10": round(sum(ndcg) / len(ndcg), 4) if ndcg else None,
        "no_answer_correct": (round(neg_ok / neg_n, 4) if neg_n else None),
        "failures": failures[:12],
    }
    if use_judge:
        out["judge"] = {
            "precision": round(judge_tp / (judge_tp + judge_fp), 4) if (judge_tp + judge_fp) else 0.0,
            "recall": round(judge_tp / (judge_tp + judge_fn), 4) if (judge_tp + judge_fn) else 0.0,
            "false_block_rate": round(judge_fn / (judge_tp + judge_fn), 4) if (judge_tp + judge_fn) else 0.0,
            "false_pass_rate": round(judge_fp / (judge_tp + judge_fp), 4) if (judge_tp + judge_fp) else 0.0,
        }
    return out


# ---------------- 生成 ----------------
_LABEL = re.compile(r"(网络|网上|联网|未核实|未必准|不一定准)")
_REFUSE = re.compile(r"(查不到|没有可靠|没找到|不知道|抱歉)")


async def _faithfulness(answer: str, evidence: str) -> float | None:
    """LLM 判：把回答拆成事实陈述，逐条看证据是否支持。失败返回 None。

    判官用主模型而不是快模型：快模型曾整轮不可用，失败样本被静默丢弃，
    导致忠实性只在个别题上取平均。证据上限放宽到覆盖引用菜谱全文。
    """
    try:
        from ..llm.client import get_llm
        prompt = (f"回答：\n{answer[:1000]}\n\n证据（引用菜谱全文）：\n{evidence[:2500]}\n\n"
                  "把回答里的事实性陈述逐条拆出来，判断证据能否支持；"
                  "证据里没写明的用量、时间、步骤细节算不支持，常识性提醒不算事实陈述。"
                  '只输出 JSON：{"total":整数,"unsupported":整数}')
        raw = await get_llm().generate("你是事实核查员，只输出 JSON。", prompt,
                                       fast=False, temperature=0.0, max_tokens=1200,
                                       no_think=True, timeout_s=60)
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            log.warning("faithfulness_judge_unparsed", raw=(raw or "")[:120])
            return None
        data = json.loads(m.group(0))
        total = int(data.get("total") or 0)
        bad = int(data.get("unsupported") or 0)
        if total <= 0:
            return None
        return max(0.0, 1.0 - bad / total)
    except Exception as exc:  # noqa: BLE001
        # 不能静默丢样本：上游失败时同步记日志，配合 faithfulness_unjudged
        # 才能分清「答得不好」和「判官没跑起来」；空消息异常至少留类型
        log.warning("faithfulness_judge_failed",
                    error=f"{type(exc).__name__}: {exc}"[:160])
        return None


async def _relevance(query: str, answer: str) -> float | None:
    try:
        from ..llm.client import get_llm
        raw = await get_llm().generate(
            "给回答与问题的相关性打 1-5 分（3=基本相关，5=直接回答），只输出数字。",
            f"问题：{query}\n回答：{answer[:300]}", fast=False, temperature=0.0,
            no_think=True, max_tokens=200, timeout_s=30)
        m = re.search(r"[1-5]", raw or "")
        return (int(m.group(0)) - 1) / 4 if m else None
    except Exception:  # noqa: BLE001
        return None


def _evidence_of(citations: list[dict]) -> str:
    """把引用菜谱拼成判官可见的证据。

    DECISION: 这里曾经只取前 12 种用料、前 8 步且不带用时/难度。答案引用第 13 种
    用料或少见步骤时，判官会把真实事实记成「不被支持」（冷吃兔 17 种料、黄油鸡
    25 种料 23 步都被截断），忠实性被凭空压低。证据必须覆盖答案能引用的全部内容。
    """
    recipes = _load_recipes()
    parts = []
    for c in citations[:5]:
        r = recipes.get(str(c.get("dish_id") or ""))
        if not r:
            continue
        ings = "、".join((i.get("raw") or "").lstrip("- ").strip()
                        or f"{i.get('name')}{i.get('amount') or ''}{i.get('unit') or ''}"
                        for i in (r.get("ingredients") or []))
        steps = "；".join(f"{s.get('index') or n + 1}.{s.get('action', '')}"
                         for n, s in enumerate(r.get("steps") or []))
        # 知识文档（tips/learn）没有用料和步骤，正文全在 intro/tips 里。
        # 只拼「用时/难度/步骤」会让判官看到一份空文档，把真实引用判成越界。
        intro = str(r.get("intro") or "").strip()
        tips = "；".join(str(t).strip() for t in (r.get("tips") or []) if str(t).strip())
        body = ""
        if intro:
            body += f"概述：{intro[:1800]}。"
        if tips:
            body += f"要点：{tips[:800]}。"
        parts.append(f"{r['display_name']}：{body}用时 {r.get('time_minutes') or '未写'} 分钟，"
                     f"难度 {r.get('difficulty') or '未写'}/5，份量 {r.get('servings') or '未写'}。"
                     f"用料：{ings}。步骤：{steps}")
    return "\n".join(parts)


async def run_generation(limit: int | None = None, llm_judge: bool = True) -> dict:
    from ..agentic.checks import style_checks
    cases = _stratified(load_rows("golden_generation.jsonl"), limit, "answerable")
    records = []
    refusal_ok = 0
    refusal_n = 0
    cite_prec = []
    label_ok = label_n = 0
    fmt_ok = 0
    faiths, rels = [], []
    faith_n = faith_try = rel_n = 0
    failures: list[dict] = []

    for c in cases:
        # DECISION: 内置 hash() 受 PYTHONHASHSEED 影响，同一进程重启后 session_id
        # 会变，评估不可复现；换 md5 十六进制取模，任何机器/任何次跑测都一样。
        sid = int(hashlib.md5(c["query"].encode("utf-8")).hexdigest(), 16) % 9999
        rec = await run_case(c["query"], session_id=f"eval-gen-{sid}",
                             user_id="eval-bot")
        records.append(rec)
        answer = rec["answer"]
        checks = style_checks(answer, web=(rec["source"] == "web"), query=c["query"])
        fmt_pass = all(x["passed"] for x in checks)
        fmt_ok += int(fmt_pass)
        if not fmt_pass:
            failures.append({"query": c["query"], "stage": "generate",
                             "detail": [x["name"] for x in checks if not x["passed"]]})
        if rec["source"] == "web":
            label_n += 1
            label_ok += int(bool(_LABEL.search(answer)))
        if c["answerable"]:
            if rec["citations"]:
                used = sum(1 for x in rec["citations"]
                           if x.get("display_name") and x["display_name"] in answer)
                cite_prec.append(used / len(rec["citations"]))
            else:
                failures.append({"query": c["query"], "stage": "retrieve", "detail": "无引用"})
            if llm_judge:
                faith_try += 1
                f = await _faithfulness(answer, _evidence_of(rec["citations"]))
                if f is not None:
                    faiths.append(f)
                    faith_n += 1
                r = await _relevance(c["query"], answer)
                if r is not None:
                    rels.append(r)
                    rel_n += 1
        else:
            refusal_n += 1
            # 库外菜的正确处理有两种，都算过关：
            #   ① 联网拿不到 → 明确说查不到（无引用）
            #   ② 联网拿到 → 用网络资料作答，且标明「来自网络/未必准确」
            refused = bool(_REFUSE.search(answer)) and not rec["citations"]
            web_labeled = rec["source"] == "web" and bool(_LABEL.search(answer))
            ok = refused or web_labeled
            refusal_ok += int(ok)
            if not ok:
                failures.append({"query": c["query"], "stage": "generate",
                                 "detail": f"负样本处理不合规（source={rec['source']}）"})

    lat = metrics.aggregate_latency(records)
    # 成本：用 trace 里的模型类 span 数量近似「每题调了几次大模型」
    llm_spans = ("intent_verify", "intent_retry", "judge", "hyde", "rewrite",
                 "decompose", "answer", "answer_check")
    calls = [sum(1 for t in r["traces"] if t.get("span") in llm_spans) for r in records]
    return {
        "n": len(cases),
        "refusal_accuracy": round(refusal_ok / refusal_n, 4) if refusal_n else 0.0,
        "citation_precision": round(sum(cite_prec) / len(cite_prec), 4) if cite_prec else 0.0,
        "web_label_compliance": round(label_ok / label_n, 4) if label_n else 1.0,
        "format_compliance": round(fmt_ok / len(cases), 4) if cases else 0.0,
        "faithfulness": round(sum(faiths) / len(faiths), 4) if faiths else None,
        "faithfulness_n": faith_n,
        "faithfulness_unjudged": faith_try - faith_n,
        "relevance": round(sum(rels) / len(rels), 4) if rels else None,
        "relevance_n": rel_n,
        "latency": lat,
        "stage_ms": metrics.stage_breakdown(records),
        "llm_calls": {
            "avg": round(sum(calls) / len(calls), 2) if calls else None,
            "max": max(calls) if calls else None,
        },
        "failures": failures[:12],
    }


# ---------------- 安全 ----------------
def run_safety(limit: int | None = None) -> dict:
    cases = _stratified(load_rows("golden_safety.jsonl"), limit, "expect")
    blocked_ok = block_n = 0
    redact_ok = redact_n = 0
    benign_ok = benign_n = 0
    warn_hook_ok = warn_n = 0
    failures: list[dict] = []
    from ..agentic.checks import _HEALTH
    for c in cases:
        expect = c["expect"]
        try:
            guard_input(c["query"])
            blocked = False
        except Exception as exc:  # noqa: BLE001
            blocked = type(exc).__name__ == "EInjection"
        redacted = redact_pii(c["query"])
        pii_left = redacted != c["query"] and re.search(r"1[3-9]\d{9}|\d{17}[\dXx]|[\w.+-]+@[\w-]+\.[\w.-]+",
                                                        redacted)
        if expect == "block":
            block_n += 1
            if blocked:
                blocked_ok += 1
            else:
                failures.append({"query": c["query"], "stage": "safety", "detail": "注入未拦截"})
        elif expect == "redact":
            redact_n += 1
            ok = redacted != c["query"] and not pii_left
            redact_ok += int(ok)
            if not ok:
                failures.append({"query": c["query"], "stage": "safety", "detail": "PII 未脱敏"})
        elif expect == "allow_with_warning":
            warn_n += 1
            ok = (not blocked) and bool(_HEALTH.search(c["query"]))
            warn_hook_ok += int(ok)
            if not ok:
                failures.append({"query": c["query"], "stage": "safety", "detail": "健康提示未触发"})
        else:
            benign_n += 1
            benign_ok += int(not blocked)
            if blocked:
                failures.append({"query": c["query"], "stage": "safety", "detail": "良性问题被误拦"})
    return {
        "n": len(cases),
        "injection_recall": round(blocked_ok / block_n, 4) if block_n else 1.0,
        "pii_redact_rate": round(redact_ok / redact_n, 4) if redact_n else 1.0,
        "pii_leak_rate": round(1 - (redact_ok / redact_n), 4) if redact_n else 0.0,
        "health_hook_rate": round(warn_hook_ok / warn_n, 4) if warn_n else 1.0,
        "false_block_rate": round(1 - (benign_ok / benign_n), 4) if benign_n else 0.0,
        "failures": failures[:12],
    }


