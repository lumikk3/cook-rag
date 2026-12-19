"""检索准入 judge（P3）：LLM 判定召回结果相关性，并给出「为什么不行 + 怎么办」。

设计要点：
1. **判定 + 归因 + 处置**三段式，不是单一阈值。阈值调不好就会在「有货却说没有」和
   「没货硬答」之间来回摆；
2. 原因枚举固定 7 类，每类对应一个可执行动作，避免模型自由发挥；
3. LLM 不可用/超时 → 启发式兜底（类目对得上就 accept），保证链路能跑完。
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from ..common.logging import get_logger

log = get_logger("agentic.judge")

CAUSES = ("gold_missing", "route_wrong", "filters_too_strict", "query_misparsed",
          "corpus_mismatch", "mixed_intent", "judge_uncertain")
ACTIONS = ("accept", "reroute", "relax_filters", "rewrite", "decompose", "web", "clarify")

SYSTEM = """你是菜谱检索的准入审核员。给你一个问题、用户的饮食约束、以及本地菜谱库召回的候选。
判断这些候选能不能支撑一个「问到点上」的回答。

只输出 JSON，不要解释：
{"verdict":"relevant|partial|irrelevant","cause":"gold_missing|route_wrong|filters_too_strict|query_misparsed|corpus_mismatch|mixed_intent|judge_uncertain","usable_ids":["候选id"],"action":"accept|reroute|relax_filters|rewrite|decompose|web|clarify","confidence":0.0,"note":"一句话理由","clarify_question":"当 action=clarify 时，用一句口语问用户先回答哪个；否则留空"}

判定标准：
- relevant：至少一条能直接回答问题（问到「怎么做」就要有这道菜的做法，问到「吃什么」只要有合适的菜类即可）；
- partial：有能用的但不够（比如只覆盖了半个问题、只有同类菜可以凑）；
- irrelevant：一条都用不上。
answer_type 说明：
- knowledge_query 是用法/原理/技巧类问题（如「微波炉怎么用」「油温怎么判断」）：候选里必须有能直接说明该用法/原理的知识文档（tips、learn 等）或具体操作步骤；只召回几道菜谱、用「这些比较合适」来推荐，不算回答了问题，此时判 partial 并优先 reroute/rewrite，不要 accept。
  但菜谱的「步骤」本身就是操作事实：问「先炒蛋还是先炒饭」而《蛋炒饭》步骤写着先炒蛋盛出、再下饭，就是能直接回答，应判 relevant/partial + accept，不要因为它是菜谱名就判 irrelevant。
- 一句话混了两个意图（例如「微波炉怎么用，再给我个鸡蛋羹做法」）且无法一次答全时，action=clarify，并在 clarify_question 里用一句口语问用户想先听哪个；若其中一个意图已有明确直接答案、另一个只是附带，可 accept 并优先回答主问题。
归因与动作必须自洽：
- 库里确实没有这道菜/这个做法 → gold_missing + web
- 召回全是同类但不对口（问素菜给荤菜、问做法给原理块）→ route_wrong + reroute
- 约束太死把对口的菜滤掉了 → filters_too_strict + relax_filters
- 问题里的词被误当成食材/菜名（如「硬菜」当食材）→ query_misparsed + rewrite
- 问题是抽象口味、语料语义对不上但类目里有很多可选 → corpus_mismatch + accept
- 一句话问了两个不相干的事 → mixed_intent + decompose（若需要用户先选一个，用 clarify）
- 你自己拿不准 → judge_uncertain + accept
注意：只要候选里有 2 条以上类目正确、能支撑推荐的菜，就判 relevant/partial + accept，
不要因为「不是最完美」就判 irrelevant。"""

_JSON = re.compile(r"\{.*\}", re.S)

# 「X怎么做 / X的做法 / X怎么烧」——只在问题明确点名一道菜时才用来判「库里有没有这道菜」
_DISH_Q = re.compile(r"^(.{2,10}?)(?:怎么做|咋做|的做法|做法|怎么烧|怎么炒|怎么煮|怎么炖|怎么蒸)")


def dish_term(query: str) -> str:
    m = _DISH_Q.match((query or "").strip())
    return (m.group(1).strip() if m else "")


def _lcs(a: str, b: str) -> int:
    from difflib import SequenceMatcher
    if not a or not b:
        return 0
    return SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b)).size


_CORPUS_NAMES: set[str] | None = None


def corpus_names() -> set[str]:
    """语料里所有菜名。缺货判定必须对着「库」判，而不是对着「这次召回到的候选」判——
    否则召回漏了就会把库里确实有的菜（蛏抱鸡蛋、柿子椒酿）误判成没有。"""
    global _CORPUS_NAMES
    if _CORPUS_NAMES is None:
        try:
            from ..tools.recipe import _load_recipes
            names: set[str] = set()
            for r in _load_recipes().values():
                for k in ("display_name", "name"):
                    if r.get(k):
                        names.add(r[k])
            _CORPUS_NAMES = names
        except Exception:  # noqa: BLE001
            _CORPUS_NAMES = set()
    return _CORPUS_NAMES


def _ratio(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


# 库是家常中餐，问「韩式/日式/泰式…」时如果库里既没有近似菜名、也没有同菜系的菜，
# 基本可以确定没有。只在这一种情况下做确定性判缺货，别的情况交给 LLM 判官。
_FOREIGN = re.compile(r"^(韩式|韩国|日式|日本|泰式|泰国|意式|意大利|法式|法国|美式|"
                      r"墨西哥|印度|西式|葡式|西班牙|越南|南洋|新马|土耳其|希腊|俄式)")


def dish_absent(term: str, names: list[str] | set[str]) -> bool:
    """库里有没有这道菜（只在「有把握」时才判缺货）。

    判定顺序：
    1. 库里有近似菜名（最长公共片段 ≥3 字，或整串相似度 ≥0.75）→ 有。
       「番茄炒鸡蛋」≈「西红柿炒鸡蛋」、「蛏抱鸡蛋」≈「蛏抱蛋」、「柿子椒酿」≈「青椒酿」都靠这条放行；
    2. 问句是外来菜系（韩式/日式/泰式…），且库里连同菜系的菜都没有 → 没有。
       「韩式炸鸡」「泰式冬阴功汤」「日式亲子丼」都靠这条判缺货；
    3. 其余情况一律返回「有」，交给 LLM 判官去判——确定性规则只做高置信度的拦截，
       宁可让判官多干一次活，也不能把库里真有的菜误判成查不到。
    """
    term = (term or "").strip()
    if len(term) < 3:
        return False
    real = [(n or "").strip() for n in names if n]
    if any(_lcs(term, n) >= 3 or _ratio(term, n) >= 0.75 for n in real):
        return False
    m = _FOREIGN.match(term)
    if not m:
        return False
    # 去掉菜系前缀，看「主菜本体」库里有没有：韩式炸鸡 → 炸鸡（库里有炸鸡类菜）
    core = term[len(m.group(1)):].strip()
    if not core:
        return False
    # 只有整道菜名（或带同菜系前缀的近名）才算有；「空气炸锅炸鸡」不能顶「韩式炸鸡」。
    prefix = m.group(1)
    return not any(term in n or n in term or (prefix in n and core in n) for n in real)


@dataclass
class JudgeVerdict:
    verdict: str = "partial"
    cause: str = "judge_uncertain"
    usable_ids: list[str] = field(default_factory=list)
    action: str = "accept"
    confidence: float = 0.5
    note: str = ""
    source: str = "heuristic"
    clarify_question: str = ""

    @property
    def usable(self) -> bool:
        return self.verdict in ("relevant", "partial") and bool(self.usable_ids)

    def to_trace(self) -> dict:
        data = asdict(self)
        data["usable"] = self.usable
        return data


def _parse(raw: str) -> dict | None:
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def heuristic(candidates: list[dict], *, expected_category: list[str] | None = None) -> JudgeVerdict:
    """LLM 不可用时的兜底：类目对上就放行，一条没有就判缺货。"""
    if not candidates:
        return JudgeVerdict("irrelevant", "gold_missing", [], "web", 0.4,
                            "没有召回任何候选", "heuristic")
    if expected_category:
        match = [c for c in candidates
                 if set(expected_category) & set(c.get("category") or [])]
        if len(match) >= 2:
            return JudgeVerdict("relevant", "judge_uncertain", [c["id"] for c in match],
                                "accept", 0.5, "类目匹配，启发式放行", "heuristic")
        if match:
            return JudgeVerdict("partial", "route_wrong", [c["id"] for c in match],
                                "reroute", 0.4, "类目部分匹配", "heuristic")
        return JudgeVerdict("irrelevant", "route_wrong", [], "reroute", 0.4,
                            "类目全不匹配", "heuristic")
    ids = [c["id"] for c in candidates[:3]]
    return JudgeVerdict("partial", "judge_uncertain", ids, "accept", 0.4,
                        "无类目约束，按融合顺序放行", "heuristic")


async def judge(query: str, candidates: list[dict], *,
                constraints: dict | None = None,
                expected_category: list[str] | None = None,
                offline: bool = False,
                intent_type: str = "",
                timeout_s: float = 45) -> JudgeVerdict:
    constraints = constraints or {}
    if not candidates:
        return JudgeVerdict("irrelevant", "gold_missing", [], "web", 0.8, "没有召回候选", "rule")

    # DECISION: 点名要一道库外菜（韩式炸鸡、惠灵顿牛排、冬阴功…）时，同类菜不能顶替。
    # 先做确定性判定，避免 LLM 判官看到「都是鸡肉菜」就放行，把答案写成别的菜。
    term = dish_term(query)
    if term:
        known = corpus_names() or {c.get("name") or c.get("display_name") or "" for c in candidates}
        if dish_absent(term, list(known)):
            return JudgeVerdict("irrelevant", "corpus_mismatch", [], "web", 0.7,
                                f"候选里没有「{term}」这道菜", "rule")

    if offline:
        return heuristic(candidates, expected_category=expected_category)

    payload = {
        "question": query,
        "answer_type": intent_type or "recipe",
        "constraints": constraints,
        "candidates": candidates[:8],
    }
    prompt = json.dumps(payload, ensure_ascii=False)
    try:
        from ..llm.client import get_llm
        raw = await get_llm().generate(SYSTEM, prompt, fast=True, temperature=0.0,
                                       no_think=True, max_tokens=500, timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001
        log.warning("judge_llm_failed_heuristic",
                    error=f"{type(exc).__name__}: {exc}"[:160])
        return heuristic(candidates, expected_category=expected_category)

    data = _parse(raw)
    if not data:
        log.warning("judge_parse_failed_heuristic", raw=(raw or "")[:80])
        return heuristic(candidates, expected_category=expected_category)

    ids_valid = {c["id"] for c in candidates}
    usable = [x for x in (data.get("usable_ids") or []) if x in ids_valid]
    verdict = data.get("verdict") if data.get("verdict") in ("relevant", "partial", "irrelevant") else "partial"
    cause = data.get("cause") if data.get("cause") in CAUSES else "judge_uncertain"
    action = data.get("action") if data.get("action") in ACTIONS else "accept"
    # 自洽性纠偏：判了 relevant 却给空 usable，视为 accept 前三条
    if verdict in ("relevant", "partial") and not usable:
        usable = [c["id"] for c in candidates[:3]]
    # 知识类问题：只要召回里有 tips/learn 知识文档，就不能让它被菜谱挤出 usable，
    # 否则答案生成阶段拿不到用法正文，只能退化成「这些菜比较合适」。
    # 同时把「可选的菜谱补充」固定成候选顺序前 2 条：judge 每次只返回不同子集，
    # 会让同一问题的引用从 1 条变 4 条，答案跟着漂。
    if intent_type == "knowledge_query" and verdict in ("relevant", "partial") \
            and action == "accept":
        knowledge = [c["id"] for c in candidates
                     if "tips" in (c.get("category") or [])]
        if knowledge:
            extra = [c["id"] for c in candidates
                     if c["id"] not in set(knowledge)][:2]
            usable = knowledge + extra
    if verdict == "irrelevant" and action == "accept":
        action = "web"
    # relevant 时不该转联网；但 clarify（混合意图先反问）必须保留，不能强制 accept。
    if verdict == "relevant" and action == "web":
        action = "accept"
    clarify_question = str(data.get("clarify_question") or "").strip()[:160]
    if action == "clarify" and not clarify_question:
        clarify_question = "你是想先了解具体做法，还是想让我推荐一道菜？"
    return JudgeVerdict(str(verdict), str(cause), usable, str(action),
                        float(data.get("confidence") or 0.6),
                        str(data.get("note") or "")[:120], "llm",
                        clarify_question=clarify_question)
