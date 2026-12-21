"""推断候选的口径校验（P0）：把「不像长期偏好」的东西挡在写库之前。

为什么单独一个模块：即时抽取（orchestrator._extract_and_store）和跨会话沉淀
（memory.consolidate）是两条写入路，口径必须一致，否则同一句话在一处被丢掉、
在另一处变成「长期偏好」。所有判断都是确定性的，不调模型。
"""
from __future__ import annotations

import re

# 厨具、做法、餐制、动作：这些是「这一顿想怎么吃」，不是长期口味。
_NON_PREFERENCE = (
    "微波炉", "电饭煲", "空气炸锅", "高压锅", "烤箱", "蒸锅", "平底锅", "不粘锅", "炒锅",
    "三菜一汤", "四菜一汤", "两菜一汤", "一菜一汤", "简餐", "快手", "便当", "套餐",
    "预制", "外卖", "剩菜", "步骤", "做法", "食谱", "菜单", "下厨", "点菜", "点外卖",
)

# 规格书 13.4 只认这几类长期饮食约束；「清爽开胃」这类形容不在此列。
_DIET_OK = re.compile(
    r"(减脂|低脂|低盐|低糖|控糖|少油|少盐|无糖|低卡|素食|吃素|纯素|忌油|无麸质|清淡)")

_CUISINE_WORDS = (
    "川菜", "湘菜", "粤菜", "鲁菜", "苏菜", "浙菜", "闽菜", "徽菜", "东北菜", "西北菜",
    "云贵菜", "家常菜", "本帮菜", "京菜", "川味", "湘味", "粤味",
)

# 「怎么/多少/吗」这类是疑问残留，不是偏好值。
_QUESTION_NOISE = re.compile(r"[0-9０-９]|多少|怎么|如何|什么|哪[个些种]|吗|呢|吧|好不好")

_MAX_VALUE = 12
_MAX_EVIDENCE = 160


def clean_evidence(evidence: str) -> str:
    """去掉引号与首尾空白，截到 160 字；用作「这句原话说过了没有」的去重键。"""
    text = (evidence or "").strip()
    text = re.sub(r"^[「『“\"'‘]+|[」』”\"'’]+$", "", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text[:_MAX_EVIDENCE]


def valid_candidate(kind: str, value: str) -> bool:
    """value 是否可能是一条「长期偏好」。宁可少记：错一条要用户手动去删。"""
    text = (value or "").strip()
    if not text or len(text) > _MAX_VALUE:
        return False
    if any(word in text for word in _NON_PREFERENCE):
        return False
    if _QUESTION_NOISE.search(text):
        return False
    if kind == "diet":
        return bool(_DIET_OK.search(text))
    if kind == "cuisine":
        return text in _CUISINE_WORDS or text.endswith(("菜", "味"))
    return True


def blocked_by_mute(value: str, muted: list[str] | set[str] | None) -> bool:
    """「别再提」= 词级屏蔽：叫停「香菜」后，含香菜的候选一律不再生成。

    DECISION: 用包含匹配而不是精确匹配。用户叫停的是这个词，不是某个字符串：
    「香菜」「香菜拌牛肉」「凉拌香菜」都应该闭嘴。只作用于推断候选，不影响检索
    与已有菜谱——「别再提」管的是猜测，不是让人搜不到这道菜。
    """
    text = _compact(value)
    if not text or not muted:
        return False
    for term in muted:
        key = _compact(term)
        if key and (key == text or key in text):
            return True
    return False


def mute_variants(term: str) -> list[str]:
    """把「鸭肉」扩成同义说法：鸭子、鸭（菜名结尾）。

    只做保守扩展：X肉 → X子 + 名字以 X 结尾。「牛油果」「鱼香肉丝」这类
    不会因为叫停「牛肉」「鱼肉」被误伤——它们的 X 不在词尾。
    """
    text = _compact(term)
    if not text:
        return []
    out = [text]
    if len(text) >= 2 and text.endswith("肉"):
        base = text[:-1]
        out.append(f"{base}子")
    return out


def muted_match(name: str, blob: str, muted: list[str] | set[str] | None) -> bool:
    """菜名/用料是否命中叫停词（含同义扩展）。给「今天吃什么」这类名字匹配用。"""
    if not muted:
        return False
    name_c = _compact(name)
    blob_c = _compact(blob)
    for term in muted:
        for variant in mute_variants(term):
            if variant and variant in blob_c:
                return True
        base = _compact(term)
        if len(base) >= 2 and base.endswith("肉") and name_c.endswith(base[:-1]):
            return True
    return False


def _compact(text: str) -> str:
    return re.sub(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()【】\[\]「」『』]", "", text or "")


def evidence_supported(evidence: str, dialogue: str, *, shingle: int = 6,
                       ratio: float = 0.5) -> bool:
    """证据是否真的来自用户原话。

    LLM 有把两条合并后自造一句的倾向；自造的证据比没有证据更糟——用户会以为
    「我明明没这么说过」。这里用 6 字滑窗覆盖率做宽松校验：完全引用必过，
    轻微改写（换标点、删虚词）也过，凭空编的句子过不了。
    """
    ev = _compact(clean_evidence(evidence))
    src = _compact(dialogue)
    if not ev or not src:
        return False
    if ev in src:
        return True
    if len(ev) < shingle:
        return False
    step = max(1, shingle // 2)
    windows = [ev[i:i + shingle] for i in range(0, len(ev) - shingle + 1, step)]
    if not windows:
        return False
    hit = sum(1 for w in windows if w in src)
    return hit / len(windows) >= ratio
