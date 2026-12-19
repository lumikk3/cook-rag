"""规则派生元数据：只从原文显式表述中抽取，不编造菜谱事实。

语料的 `cuisine/flavor` 原本留空等 LLM 打标，`tools` 又只认「必备原料和工具」
一节，导致按口味/菜系/厨具筛选时大量菜被误排除。这里改为可追溯的规则派生：

- 每条派生值都保留原文证据（`evidence`），供侧车文件审计；
- 只认明确写出的词（「川味」「麻辣」「微波炉」），不做隐含推断；
- 派生值只用于筛选与排序，不写进回答冒充原文事实。
"""
from __future__ import annotations

import re

# 菜系：只认原文明确出现的菜系/地域表述
_CUISINE_TERMS: dict[str, tuple[str, ...]] = {
    "粤菜": ("粤式", "粤菜", "广式", "广东菜"),
    "川菜": ("川味", "川菜", "四川菜", "重庆菜"),
    "湘菜": ("湘菜", "湖南菜", "湘味", "湘式", "湖南风味"),
    "鲁菜": ("鲁菜", "山东菜"),
    "苏菜": ("苏菜", "淮扬菜", "江苏菜"),
    "浙菜": ("浙菜", "浙江菜", "杭帮菜"),
    "闽菜": ("闽菜", "福建菜"),
    "徽菜": ("徽菜", "安徽菜"),
    "东北菜": ("东北菜", "东北风味"),
    "西北菜": ("西北菜", "新疆菜", "陕西菜", "甘肃菜"),
    "云贵菜": ("云南菜", "贵州菜", "傣味"),
    "潮汕菜": ("潮汕菜", "客家菜"),
    "本帮菜": ("本帮菜", "上海菜"),
    "鄂菜": ("鄂菜", "湖北菜"),
    "豫菜": ("豫菜", "河南菜"),
    "赣菜": ("赣菜", "江西菜"),
    "桂菜": ("桂菜", "广西菜"),
    "京菜": ("京菜", "北京菜"),
    "西式": ("西式", "意式", "法式", "美式", "地中海菜"),
    "日式": ("日式", "和风"),
    "韩式": ("韩式", "韩国菜"),
    "东南亚菜": ("泰式", "越南菜", "东南亚菜"),
}

# 口味：与 intent.lexicon.FLAVOR_HINTS 的五个口径对齐，方便偏好加权
_FLAVOR_TERMS: dict[str, tuple[str, ...]] = {
    "辣": ("麻辣", "香辣", "微辣", "辛辣", "辣味", "鲜辣", "酸辣", "甜辣"),
    "酸甜": ("酸甜", "糖醋", "酸酸甜甜"),
    "清淡": ("清淡", "清爽", "原汁原味", "不油腻"),
    "重口": ("重口", "浓郁", "下饭", "咸香"),
    "鲜": ("鲜香", "鲜美", "咸鲜"),
}

# 工具别名：按原文出现顺序归一，过滤时用统一名称
_TOOL_ALIASES: tuple[tuple[str, str], ...] = (
    ("空气炸锅", "空气炸锅"), ("电饭煲", "电饭煲"), ("微波炉", "微波炉"),
    ("高压锅", "高压锅"), ("压力锅", "高压锅"), ("电饼铛", "电饼铛"),
    ("破壁机", "破壁机"), ("料理机", "料理机"), ("不粘锅", "不粘锅"),
    ("平底煎锅", "平底锅"), ("平底锅", "平底锅"), ("炒锅", "炒锅"),
    ("蒸锅", "蒸锅"), ("汤锅", "汤锅"), ("砂锅", "砂锅"), ("炖锅", "炖锅"),
    ("奶锅", "奶锅"), ("小锅", "小锅"), ("烤箱", "烤箱"), ("烤盘", "烤盘"),
    ("蒸屉", "蒸屉"), ("蒸笼", "蒸笼"), ("蒸架", "蒸架"),
    ("密封袋", "密封袋"), ("厨房用夹", "厨房用夹"), ("厨房纸", "厨房纸"),
    ("锡纸", "锡纸"), ("保鲜膜", "保鲜膜"), ("温度计", "温度计"),
    ("漏勺", "漏勺"), ("烤网", "烤网"), ("烤架", "烤架"), ("刷子", "刷子"),
)
_TOOL_NEG = re.compile(r"(无需|不用|没有|不需要|免)[^，。；]{0,4}$")
_SENTENCE_RE = re.compile(r"[^。！？\n]+[。！？]?")

_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUM = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十]+)"
_DURATION = re.compile(rf"({_NUM})\s*(?:个)?\s*(小时|钟头|分钟)")


def _cn_number(token: str) -> float | None:
    token = token.strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        pass
    if "十" in token:
        head, _, tail = token.partition("十")
        tens = _CN_DIGITS.get(head, 1) if head else 1
        ones = _CN_DIGITS.get(tail, 0) if tail else 0
        return float(tens * 10 + ones)
    return float(_CN_DIGITS[token]) if token in _CN_DIGITS else None


def _to_minutes(num: float, unit: str) -> int:
    return int(round(num * 60)) if unit in ("小时", "钟头") else int(round(num))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def parse_total_time(text: str) -> int | None:
    """从简介抽总耗时，优先「从备料到上桌/总共/实际」等总时长表述。"""
    if not text:
        return None
    sentences = _sentences(text)
    total_markers = ("总共", "一共", "合计", "总计", "全程", "整体",
                     "从备料", "从准备", "从切配", "从煮", "从上桌", "实际",
                     "完成", "出锅", "上桌", "前后", "通常")
    approx_markers = ("大约", "大概", "约", "只需", "仅需", "耗时", "用时", "需要")
    # 「半个小时」「一刻钟」这类中文写法单独处理
    for s in sentences:
        if re.search(r"半\s*个?\s*小时", s) and any(
                m in s for m in total_markers + approx_markers):
            return 30
        if re.search(r"一\s*刻钟", s) and any(m in s for m in total_markers + approx_markers):
            return 15
    # 先找明确的「总耗时」句；避免把「腌制 20 分钟」当成整道菜耗时
    for s in sentences:
        if any(m in s for m in total_markers):
            m = _DURATION.search(s)
            if m:
                num = _cn_number(m.group(1))
                if num is not None:
                    return _to_minutes(num, m.group(2))
    # 分段时间求和：备菜 7 分钟 + 烹饪 10 分钟
    segments = re.findall(r"(?:备菜|准备|腌制|烹饪|炒制|炖煮|蒸制|烤制|焖制)"
                          rf"[^\d一二两三四五六七八九十]{{0,4}}({_NUM})\s*(分钟|小时)",
                          text)
    if len(segments) >= 2:
        total = 0.0
        for token, unit in segments:
            num = _cn_number(token)
            if num is not None:
                total += _to_minutes(num, unit)
        if total:
            return int(total)
    # 单句的近似总耗时
    for s in sentences:
        if any(m in s for m in approx_markers):
            m = _DURATION.search(s)
            if m:
                num = _cn_number(m.group(1))
                if num is not None:
                    return _to_minutes(num, m.group(2))
    return None


def derive_cuisine(name: str, intro: str, tips: list[str] | None = None,
                   ) -> tuple[list[str], dict[str, str]]:
    """从菜名/简介/贴士的显式菜系词派生 cuisine，并返回证据。"""
    hay = " ".join([name, intro])
    out: list[str] = []
    evidence: dict[str, str] = {}
    for cuisine, terms in _CUISINE_TERMS.items():
        for term in terms:
            if term in hay:
                out.append(cuisine)
                evidence[cuisine] = next(
                    (s for s in _sentences(hay) if term in s), term)
                break
    return out, evidence


def derive_flavor(name: str, intro: str, tips: list[str] | None = None,
                  ) -> tuple[list[str], dict[str, str]]:
    hay = " ".join([name, intro])
    out: list[str] = []
    evidence: dict[str, str] = {}
    for flavor, terms in _FLAVOR_TERMS.items():
        for term in terms:
            if term in hay:
                out.append(flavor)
                evidence[flavor] = next(
                    (s for s in _sentences(hay) if term in s), term)
                break
    return out, evidence


def derive_tools(text: str, declared: list[str] | None = None,
                 ) -> tuple[list[str], dict[str, str]]:
    """全篇扫描明确提到的厨具；否定语境（无需烤箱）跳过。"""
    out = list(dict.fromkeys(declared or []))
    evidence: dict[str, str] = {}
    for alias, canonical in _TOOL_ALIASES:
        for m in re.finditer(re.escape(alias), text):
            head = text[max(0, m.start() - 8):m.start()]
            if _TOOL_NEG.search(head):
                continue
            sentence = next((s for s in _sentences(text)
                             if alias in s), alias)
            if canonical not in out:
                out.append(canonical)
            evidence.setdefault(canonical, sentence)
            break
    return out, evidence


def derive_servings(text: str) -> int | None:
    """从「每 2 份 / 每份 / 2 人份 / 一人食 / 够 3 人吃」派生份量。"""
    if re.search(r"一人食|单人份|一个人吃", text):
        return 1
    if re.search(r"双人份|两人份|两个人吃", text):
        return 2
    m = re.search(rf"({_NUM})\s*人\s*(?:份|吃|食)", text)
    if m:
        num = _cn_number(m.group(1))
        return int(num) if num else None
    m = re.search(rf"每\s*({_NUM})\s*份", text)
    if m:
        num = _cn_number(m.group(1))
        return int(num) if num else None
    if re.search(r"每\s*份", text):
        return 1
    m = re.search(rf"(?:够|供|适合)\s*({_NUM})\s*[人位]", text)
    if m:
        num = _cn_number(m.group(1))
        return int(num) if num else None
    return None


def derive_all(name: str, intro: str, full_text: str,
               declared_tools: list[str] | None = None,
               tips: list[str] | None = None) -> dict:
    """一次派生全部缺失元数据，带 provenance，供侧车文件与解析器共用。"""
    cuisine, cuisine_ev = derive_cuisine(name, intro, tips)
    flavor, flavor_ev = derive_flavor(name, intro, tips)
    tools, tool_ev = derive_tools(full_text, declared_tools)
    return {
        "time_minutes": parse_total_time(intro),
        "servings": derive_servings(full_text),
        "tools": tools,
        "cuisine": cuisine,
        "flavor": flavor,
        "provenance": {
            "cuisine": cuisine_ev,
            "flavor": flavor_ev,
            "tools": tool_ev,
        },
    }
