"""开放式烹饪约束：把「少油/软烂/带饭/不揉面」映射成可执行的检索信号。

这些条件不是 `Filters` 的硬契约字段，硬塞进 `include_ingredients` 会把召回打空。
这里用两类轻量信号：
- 菜谱侧派生标签（prefer_tags）：只从原文显式表述或可核对的结构事实生成；
- 查询侧排除词（avoid_step_terms）与排除类目（exclude_categories）。

标签只参与排序/过滤，不写进答案冒充原文事实。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ingredient_family import is_seasoning

_MEAT = re.compile(r"(猪|牛|羊|鸡(?!蛋)|鸭|鹅|鱼|虾|蟹|贝|蛤|肉|排骨|培根|火腿|腊肠|香肠|内脏|肝|肚|鱿|墨鱼)")
_VEG = re.compile(r"(菜|瓜|豆|菇|菌|笋|藕|茄|椒|萝卜|番茄|西红柿|土豆|山药|南瓜|玉米|西兰花|花菜|芹菜|菠菜|生菜|白菜|木耳|海带|豆腐|葱|姜|蒜)")

_LIGHT_WORDS = ("清淡", "少油", "不油腻", "别太油", "低脂", "减脂", "低盐", "清爽")
_LIGHT_RE = re.compile(r"(?<!多)少盐")
_SOFT_WORDS = ("软烂", "软嫩", "软糯", "入口即化", "酥烂", "好嚼", "牙口", "老人", "易嚼", "易消化")
# 「一荤一素/有荤有素」描述的是整桌结构，不是每道菜都要有肉有菜；
# 塞进单菜过滤会把纯素菜（蒜蓉西兰花）全部排掉。只保留单菜层面的表述：
# 「半荤/半荤半素」指一道菜里有肉也有菜，可以落到单道菜的标签上。
_BALANCE_WORDS = ("有肉有菜", "营养均衡", "半荤", "半荤半素")
_REHEAT_WORDS = ("带饭", "便当", "上班带", "复热", "第二天热", "微波炉热", "隔夜", "前一晚做好")
_QUICK = re.compile(r"(十分钟|十五分钟|二十分钟|半小时|\b(?:10|15|20|30)\s*分钟)")
_KNOWLEDGE_TERMS = ("生熟", "案板", "交叉污染", "食品安全", "食物中毒", "发霉", "变质",
                   "保存", "储存", "冷藏", "冷冻", "解冻", "复热", "加热",
                   "微波炉", "油温", "焯水", "火候", "刀工", "腌制", "发酵",
                   "杀菌", "保鲜", "隔夜", "蒸锅", "烤箱", "空气炸锅")
_TAG_EXPANSION = {
    "清淡": "清淡 少油 蒸 煮",
    "软烂": "软烂 软嫩 炖 蒸",
    "有肉有菜": "荤素 搭配 蔬菜 肉",
    "适合复热": "下饭 炒 炖 可复热",
    "下饭": "下饭 入味 米饭",
    "快手": "快手 简单 15分钟",
}
_NO_SOUP = re.compile(r"(不要|别|不带|少|免)[^，。；]{0,4}(汤|汤水|汤汤水水)")
_NO_KNEAD = re.compile(r"(不想|不|别|懒得|不用)[^，。；]{0,3}(揉面|和面|发面|擀面)")
_REHEAT_TOOL = re.compile(r"(?:第二天|次日|上班|带饭|便当)[^，。；]{0,10}(?:用)?微波炉(?:热|加热|复热)(?:一下)?")


@dataclass(frozen=True)
class SoftConstraints:
    prefer_tags: tuple[str, ...] = ()
    prefer_categories: tuple[str, ...] = ()
    avoid_step_terms: tuple[str, ...] = ()
    exclude_categories: tuple[str, ...] = ()
    normalized_query: str | None = None

    def to_trace(self) -> dict:
        return {
            "prefer_tags": list(self.prefer_tags),
            "prefer_categories": list(self.prefer_categories),
            "avoid_step_terms": list(self.avoid_step_terms),
            "exclude_categories": list(self.exclude_categories),
            "normalized": bool(self.normalized_query),
        }


def derive_recipe_tags(recipe: dict) -> set[str]:
    """从一条菜谱的原文/结构化事实派生标签，阈值刻意保守。"""
    cats = set(recipe.get("category") or [])
    flavor = set(recipe.get("flavor") or [])
    text = " ".join([
        str(recipe.get("name") or ""),
        str(recipe.get("intro") or ""),
        " ".join(str(t) for t in (recipe.get("tips") or [])),
        " ".join(str(s.get("action") or "") for s in (recipe.get("steps") or [])),
    ])
    tags: set[str] = set()
    if "清淡" in flavor or any(w in text for w in _LIGHT_WORDS):
        tags.add("清淡")
    if any(w in text for w in _SOFT_WORDS) or re.search(r"(炖|蒸|焖)", text):
        tags.add("软烂")
    if cats & {"meat_dish", "vegetable_dish", "staple"} \
            and not cats & {"soup", "drink", "dessert", "tips"}:
        tags.add("适合复热")
    names = [str(i.get("name") or "") for i in (recipe.get("ingredients") or [])
             if not is_seasoning(str(i.get("name") or ""))]
    if any(_MEAT.search(n) for n in names) and any(_VEG.search(n) for n in names):
        tags.add("有肉有菜")
    # 原文自己说「下饭」才算，不从菜名/类目推断。
    if "下饭" in text:
        tags.add("下饭")
    if int(recipe.get("time_minutes") or 999) <= 20:
        tags.add("快手")
    return tags


def knowledge_terms(query: str) -> list[str]:
    q = query or ""
    terms = [term for term in _KNOWLEDGE_TERMS if term in q]
    # 「生熟案板」原文可能只写「食品安全」，用同组术语把标题也拉进候选
    if any(w in q for w in ("生熟", "案板", "砧板", "交叉污染", "食物中毒", "食品安全")):
        for term in ("食品安全", "交叉污染", "食物中毒"):
            if term not in terms:
                terms.append(term)
    return terms


def expand_query(query: str, tags: tuple[str, ...] | list[str]) -> str:
    """把派生标签展开成少量语义近词，只用于召回，不改写用户原话。"""
    extra: list[str] = []
    for tag in tags:
        for word in _TAG_EXPANSION.get(str(tag), "").split():
            if word and word not in query and word not in extra:
                extra.append(word)
    return f"{query} {' '.join(extra)}".strip() if extra else query


def soft_constraints(query: str) -> SoftConstraints:
    q = query or ""
    prefer: list[str] = []
    for tag, words in (("清淡", _LIGHT_WORDS), ("软烂", _SOFT_WORDS),
                       ("有肉有菜", _BALANCE_WORDS), ("适合复热", _REHEAT_WORDS)):
        if any(w in q for w in words) or (tag == "清淡" and _LIGHT_RE.search(q)):
            prefer.append(tag)
    # 「带饭/便当」通常要一份有蛋白有蔬菜的菜，否则只推主食/汤
    if "适合复热" in prefer and "有肉有菜" not in prefer:
        prefer.append("有肉有菜")
    prefer_categories: list[str] = []
    # 带饭但没点名饭/面/粥时，主食不是「带一份菜」的首选；优先正经的荤素菜。
    q_no_pack = q.replace("带饭", "").replace("便当", "")
    if "适合复热" in prefer and not re.search(r"(饭|面|粥|主食|饺子|包子|馒头)", q_no_pack):
        if "下饭" not in prefer:
            prefer.append("下饭")
        # 前一晚备好第二天的菜，优先能在 20 分钟内做完的，避免为带饭熬一小时。
        if "快手" not in prefer:
            prefer.append("快手")
        # 带饭默认想要一份荤菜主菜；明确说「素」时才把素菜放前面。
        prefer_categories = (["vegetable_dish"] if "素" in q
                             else ["meat_dish", "aquatic"])
    if _QUICK.search(q) and "快手" not in prefer:
        prefer.append("快手")
    avoid: list[str] = []
    if _NO_KNEAD.search(q):
        avoid = ["揉面", "和面", "发面", "擀面"]
    exclude: list[str] = []
    if _NO_SOUP.search(q):
        exclude = ["soup", "drink"]
    normalized = None
    if any(w in q for w in ("带饭", "便当", "上班带", "第二天", "前一晚做好")):
        normalized = _REHEAT_TOOL.sub("复热", q)
    return SoftConstraints(prefer_tags=tuple(prefer),
                           prefer_categories=tuple(prefer_categories),
                           avoid_step_terms=tuple(avoid),
                           exclude_categories=tuple(exclude),
                           normalized_query=normalized)
