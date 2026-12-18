"""意图词表：把「硬菜 / 素菜 / 主食 / 汤」这类类别愿望映射成硬过滤条件。

DECISION: 这里只做「类目 + 口味」两类映射，不做菜名匹配（菜名由 classifier 数据驱动）。
词表故意保守：命中即加过滤，误杀成本高于漏判（漏判还能靠向量兜，误杀会把唯一正确的菜滤掉）。
"""
from __future__ import annotations

import re

# 类目词 → 语料 category（与 HowToCook 目录一致）
CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    "meat_dish": ("硬菜", "荤菜", "肉菜", "大菜", "扎实", "管饱", "有肉", "下饭"),
    "vegetable_dish": ("素菜", "青菜", "素的", "全素", "蔬菜"),
    "soup": ("汤", "煲汤", "汤羹", "炖汤", "靓汤"),
    "staple": ("主食", "米饭", "面条", "馒头", "饺子", "粥", "炒饭", "拌面", "带饭", "便当", "面食"),
    "aquatic": ("海鲜", "水产", "鱼虾"),
    "dessert": ("甜品", "甜点", "蛋糕", "点心", "甜口", "甜的"),
    "breakfast": ("早餐", "早饭"),
    "drink": ("饮料", "饮品", "喝点", "喝的"),
}

# 口味词（不参与过滤，只写进 prompt，让回答贴合）
FLAVOR_HINTS: dict[str, tuple[str, ...]] = {
    "辣": ("辣", "麻辣", "香辣", "微辣"),
    "酸甜": ("酸甜", "糖醋", "酸酸甜甜"),
    "清淡": ("清淡", "少油", "不油腻", "清爽"),
    "重口": ("重口", "下饭", "够味", "咸香"),
    "鲜": ("鲜", "鲜香"),
}

# 否定词前缀：出现这些词时该词条不应被当成愿望（"不想吃硬菜"）
_NEG = re.compile(r"(不想|不要|不吃|别|不想要|吃腻了)")

_CATEGORY_RE = {
    cat: re.compile("(" + "|".join(re.escape(w) for w in words) + ")")
    for cat, words in CATEGORY_HINTS.items()
}


def infer_categories(query: str) -> list[str]:
    """从问句里推类目。同一句中「不想吃硬菜」这类否定语境不推类目。"""
    out: list[str] = []
    for cat, pattern in _CATEGORY_RE.items():
        m = pattern.search(query)
        if not m:
            continue
        head = query[max(0, m.start() - 3): m.start()]
        if _NEG.search(head) or _NEG.search(query[m.start(): m.start() + 4]):
            continue
        out.append(cat)
    # 「有肉」+「汤」同时出现时以汤为准（排骨汤是汤不是荤菜）
    if "soup" in out and "meat_dish" in out and "汤" in query:
        out.remove("meat_dish")
    if "staple" in out and "soup" in out and re.search(r"(粥|面)", query):
        out.remove("soup")
    # 「咸粥配什么小菜」里的「粥」会把类目锁成主食，检索结果全是饭面；小菜/凉菜
    # 按素菜找才有可推荐的菜。
    if re.search(r"(小菜|配菜|凉拌菜|凉菜|下酒菜)", query):
        return ["vegetable_dish"]
    return out


def infer_flavors(query: str) -> list[str]:
    out: list[str] = []
    for name, words in FLAVOR_HINTS.items():
        if any(w in query for w in words):
            head = query[max(0, query.find(words[0]) - 3): query.find(words[0])]
            if _NEG.search(head):
                continue
            out.append(name)
    return out
