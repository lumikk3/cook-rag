"""意图驱动的检索路由（P3）。

两条职责：
1. `plan_channels()`：按意图决定用哪几路召回（语义 / 关键词 / 图谱），不确定就三路全上；
2. `decide()`：保留旧的目标级判定（knowledge / web / sql / none），供生活类、库存类问句分流。

DECISION: 通道选择只看意图与实体，不看 query 字符串模板，避免"词表对打"式自我验证。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from ..common.logging import get_logger

log = get_logger("agentic.router")

_WEB_PATTERN = __import__("re").compile(
    r"(哪家|餐厅|饭馆|馆子|外卖|最近|附近|南昌|北京|上海|好吃的店|推荐店|超市|菜市场)")
_SQL_PATTERN = __import__("re").compile(r"(我家有|家里有|库存|价格|多少钱|成本|采购)")

# 意图 → 默认通道集合（colbert = bge-m3 晚交互，见 retrieval/colbert.py）
# colbert 不写在默认里：它由 complexity() 按需追加，短问句不额外付这份算力
_CHANNELS: dict[str, tuple[str, ...]] = {
    "recipe_detail": ("vector", "keyword"),
    "knowledge_query": ("vector", "keyword"),
    "ingredient_substitute": ("keyword", "graph"),
    "portion_calc": ("keyword", "graph"),
    "meal_plan": ("vector", "keyword", "graph"),
    "recipe_recommend": ("vector", "keyword", "graph"),
    "preference_update": (),
    "chitchat": (),
    "out_of_scope": (),
}

_ALL = ("vector", "keyword", "graph")
_ALL_WITH_COLBERT = ("vector", "keyword", "graph", "colbert")

# 「复杂问题」判定用的信号词：对比、多目标、追加诉求
_COMPARE = __import__("re").compile(
    r"(和|跟|与|比|还是|哪个更|哪一个|分别|同时|既.{0,6}又|另外|顺便|还有|以及)")
_FOREIGN_INTENTS = ("meal_plan",)  # 配餐靠类目与营养搭配，词级晚交互收益低

# 只有「用现有食材做/拿什么替」这类问句才真需要图谱走食材关系；
# 光在问句里提到食材（"花椒什么时候下"）不该把图谱拉进来，否则纯属空转烧钱。
_ING_DRIVEN = __import__("re").compile(
    r"((有|用|拿|剩|只剩|家里有|我有).{0,10}(能做什么|做点什么|做什么|能做啥|可以做|有啥做))"
    r"|((没有|没了|用完|缺|用光).{0,8}(替|换|用什么|拿什么|怎么办))"
)


def ingredient_driven(query: str) -> bool:
    return bool(_ING_DRIVEN.search(query or ""))


def complexity(query: str, *, conf: float | None = None,
               constraints: int = 0) -> tuple[int, list[str]]:
    """复杂问题打分（0–5）。≥2 判复杂，复杂才加 colbert、或干脆全通道。

    五项各算 1 分，理由会写进 trace，便于评估时核对为什么加了 colbert：
      1) 句长 > 24 字（长句往往叠加多个条件）
      2) 约束实体 ≥2 个（食材/忌口/人数/时间/口味）
      3) 含对比或多目标词（还是/哪个更/分别/另外…）
      4) 问句里出现多个问号或「以及/还有」这类追加结构
      5) 意图置信度 < 0.55（分类本身就不确定）
    """
    q = query or ""
    score = 0
    why: list[str] = []
    if len(q) > 24:
        score += 1
        why.append(f"长句{len(q)}字")
    if constraints >= 2:
        score += 1
        why.append(f"约束{constraints}个")
    if _COMPARE.search(q):
        score += 1
        why.append("含对比/多目标词")
    if q.count("？") + q.count("?") >= 2 or ("以及" in q and ("还有" in q or "另" in q)):
        score += 1
        why.append("多子问题")
    if conf is not None and conf < 0.55:
        score += 1
        why.append(f"意图置信度{conf:.2f}")
    # 约束实体抽不出东西时（「要清淡又要有肉，家里有小孩」这类形容整桌菜的说法），
    # 靠约束词密度兜住复杂度，否则这类多条件推荐会被当成简单问句、丢通道。
    hits = set(_CONSTRAINT_HINT.findall(q))
    if len(hits) >= 2:
        score += 1
        why.append(f"多处约束词{len(hits)}个")
    return score, why


@dataclass
class ChannelPlan:
    channels: list[str]
    reason: str
    uncertain: bool = False
    target: str = "knowledge"
    graph_mode: str = "off"   # off | local | global | hybrid

    def to_trace(self) -> dict:
        return asdict(self)


@dataclass
class RouteDecision:
    target: str  # knowledge | web | sql | none
    reason: str
    probe_score: float | None = None
    extra: dict = field(default_factory=dict)


def _pattern_from_cfg(section: str, key: str, default: re.Pattern) -> re.Pattern:
    """routing.yaml 里配置了词表就按配置编译；没配才用内置兜底。"""
    from ..settings import get_settings
    pats = ((get_settings().routing_cfg.get(section) or {}).get(key)) or []
    pats = [str(p) for p in pats if str(p).strip()]
    if not pats:
        return default
    return re.compile("|".join(re.escape(p) for p in pats))


def decide(query: str, probe_top1_score: float | None = None) -> RouteDecision:
    """目标级分流：生活服务 / 库存 / 知识库 / 闲聊。词表来自 config/routing.yaml。"""
    if _pattern_from_cfg("decision", "web_patterns", _WEB_PATTERN).search(query):
        return RouteDecision("web", "本地生活/店家类，语料外")
    if _pattern_from_cfg("decision", "sql_patterns", _SQL_PATTERN).search(query):
        return RouteDecision("sql", "家庭库存/价格类，走结构化表")
    if probe_top1_score is not None and probe_top1_score < 0.1:
        return RouteDecision("none", "探针无命中，降级澄清")
    return RouteDecision("knowledge", "语料内烹饪问题")


def plan_channels(intent_type: str, *, uncertain: bool = False,
                  has_dish: bool = False, has_ingredients: bool = False,
                  has_entities: bool = False, complexity_score: int = 0,
                  query: str = "") -> ChannelPlan:
    """按意图选通道 + 决定图模式（方案 5.4 判定表）。

    - 不确定（FastText 低置信 / LLM 改判 / 多意图）→ 三路召回全上，靠 RRF 兜住；
    - 图谱只在有实体（食材/工具）或概览问句时才有意义，否则空转；
    - 复杂问题（complexity ≥2）：在默认通道上补 colbert（配餐类除外，靠类目搭配）；
    - graph_mode：菜名点杀→off；有实体→local；无实体+概览词→global；两者都有→hybrid。
    """
    base = list(_CHANNELS.get(intent_type, _ALL))
    graph_mode = _graph_mode(intent_type, has_dish=has_dish, has_entities=has_entities,
                             query=query)
    # 菜名已经点明时不必因为置信度低就把图谱也拉上：语义+关键词已经够准，加图谱纯烧钱
    if uncertain and not (has_dish and intent_type in ("recipe_detail", "knowledge_query")):
        base = list(_ALL)
        # 意图都没认准（比如 FastText 0.16 判成 out_of_scope）时，别再让图谱按
        # 「这个意图用不上图」被摘掉——多花一次 20–100ms 的图查询，比漏掉约束类信息便宜。
        if graph_mode == "off":
            graph_mode = "hybrid"

    if intent_type in ("recipe_detail", "knowledge_query") and has_ingredients and (
            not query or ingredient_driven(query)):
        # 问到食材层面（"没有葱用什么代替"式）时图谱才有边可走
        if "graph" not in base:
            base.append("graph")

    if complexity_score >= 2 and base and intent_type not in _FOREIGN_INTENTS:
        if "colbert" not in base:
            base.append("colbert")

    # graph_mode 是最终裁决：off 时把 graph 摘掉，需要时补上
    if graph_mode == "off":
        base = [c for c in base if c != "graph"]
    elif "graph" not in base:
        base.append("graph")

    if not base:
        return ChannelPlan([], "该意图不需要检索", False, graph_mode="off")

    reason = f"{intent_type} → {'/'.join(base)}"
    if uncertain:
        reason = f"{intent_type}（意图不确定，三路全上）→ {'/'.join(base)}"
    if has_dish and intent_type == "recipe_detail":
        reason += "（菜名明确）"
    if complexity_score >= 2:
        reason += f"（复杂问题，复杂分 {complexity_score}，已加词级晚交互）"
    if graph_mode != "off":
        reason += f"（图模式 {graph_mode}）"
    elif "graph" in _CHANNELS.get(intent_type, ()):
        reason += "（无实体/无概览词，图谱关闭）"
    return ChannelPlan(base, reason, uncertain, graph_mode=graph_mode)


def _graph_mode(intent_type: str, *, has_dish: bool, has_entities: bool,
                query: str) -> str:
    """图模式判定（方案 5.4 的表）。

    DECISION: 「菜名点杀」优先判 off——「红烧肉怎么做」有实体也有菜名，
    但用户要的是那道菜的做法，图里没有额外信息可给，拉图只是多一跳延迟。
    """
    from ..retrieval.graph_global import has_overview_intent
    overview = has_overview_intent(query)
    if intent_type in ("chitchat", "out_of_scope", "preference_update"):
        return "off"
    if intent_type in ("portion_calc", "knowledge_query") and not has_entities and not overview:
        return "off"
    if intent_type == "recipe_detail":
        return "local" if (has_entities and not has_dish) else "off"
    if intent_type == "ingredient_substitute":
        return "local"
    if intent_type == "meal_plan":
        return "hybrid"
    if has_entities and overview:
        return "hybrid"
    if has_entities:
        return "local"
    if overview:
        return "global"
    # 推荐类长句（「清淡点又要有肉，三个人份，二十分钟，还想配个汤」）既没有点名菜、
    # 也抽不出食材，但约束很多——这时图里的风味/品类/技法边正好能当约束用，
    # 社区摘要也能给出「清淡 / 快手」这类方向的菜池。短句（「推荐几道家常菜」）照旧 off。
    if intent_type == "recipe_recommend" and _vague_recommend(query):
        return "hybrid"
    return "off"


_CONSTRAINT_HINT = re.compile(
    r"(份|个人|人吃|分钟|小时|清淡|不辣|微辣|辣|少油|不油|油炸|素|荤|汤|下饭|快手|简单|新手|孩子|一锅|体面|酸甜)")


def _vague_recommend(query: str) -> bool:
    """没有实体、没有概览词的推荐句，是否约束多到值得拉图。"""
    if len(query) >= 18:
        return True
    if len(re.findall(r"[，,、；;]", query)) >= 2:
        return True
    return len(_CONSTRAINT_HINT.findall(query)) >= 2


def fallback_plan(current: list[str], cause: str, graph_mode: str = "off") -> ChannelPlan:
    """judge 归因为 route_wrong 时换一组通道再试一次。

    首次已失败，所以这里往「更宽」换：三路召回 + 词级晚交互全上，
    靠 RRF 兜住；colbert 只是在粗筛候选上重打分，成本不随宽度线性涨。
    DECISION: 不再无条件把 graph 加回来——v1 的 fallback 每次都会补 graph，
    图空转时等于白付一次 Neo4j 往返。只有原来就允许图（graph_mode≠off）才保留。
    """
    candidates = {
        "vector": ("keyword", "graph"),
        "keyword": ("vector", "graph"),
        "graph": ("vector", "keyword"),
        "colbert": ("vector", "keyword"),
    }
    swapped: list[str] = []
    for ch in (candidates.get(current[0], _ALL_WITH_COLBERT) if current else _ALL_WITH_COLBERT):
        if ch not in swapped:
            swapped.append(ch)
    if set(swapped) == set(current):
        swapped = list(_ALL_WITH_COLBERT)
    if graph_mode == "off":
        swapped = [c for c in swapped if c != "graph"]
    return ChannelPlan(swapped, f"judge 判 route_wrong({cause}) → 换通道 {'/'.join(swapped)}",
                       graph_mode=graph_mode)
