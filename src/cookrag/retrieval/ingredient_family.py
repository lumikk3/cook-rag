"""食材族归一与约束匹配。

检索层如果只做字面匹配，「牛肉」会漏掉牛里脊/牛腩/牛腱子，「海鲜」会放过鳕鱼。
这里把常见食材归到族上，只用于过滤与约束校验，不改变 recipes.jsonl 的字段契约。
"""
from __future__ import annotations

import re

from ..common.models import Filters

FAMILIES: dict[str, tuple[str, ...]] = {
    "牛肉": ("牛肉", "牛里脊", "牛腩", "牛腱", "牛柳", "牛筋", "牛肋",
             "肥牛", "黄牛", "碎牛肉", "牛肉末", "牛肉卷", "牛排"),
    "猪肉": ("猪肉", "五花肉", "猪里脊", "里脊肉", "排骨", "肋排", "猪排",
             "肉末", "肉丝", "肉片", "肉馅", "培根", "火腿", "腊肠", "香肠",
             "猪蹄", "肘子", "猪肝", "猪腰", "肉丁"),
    "鸡肉": ("鸡肉", "鸡翅", "鸡腿", "鸡胸", "鸡排", "鸡爪", "鸡胗",
             "整鸡", "土鸡", "三黄鸡", "鸡块", "鸡丁", "鸡丝", "鸡米花"),
    "鸭肉": ("鸭肉", "鸭腿", "鸭翅", "鸭胸", "鸭脖", "烤鸭", "板鸭",
             "老鸭", "鸭掌", "鸭胗", "鸭子"),
    "羊肉": ("羊肉", "羊排", "羊腿", "羊蝎子", "肥羊", "羊腩", "羊里脊"),
    "鱼": ("鱼肉", "鱼片", "鱼头", "鱼柳", "草鱼", "鲈鱼", "鳕鱼", "巴沙鱼",
           "鲤鱼", "鲫鱼", "带鱼", "三文鱼", "黄花鱼", "鲳鱼", "鱼"),
    "虾": ("虾仁", "虾肉", "基围虾", "小龙虾", "明虾", "河虾", "虾"),
    "蟹": ("螃蟹", "肉蟹", "大闸蟹", "梭子蟹", "蟹"),
    "贝类": ("贝", "蛤", "蛏", "扇贝", "生蚝", "牡蛎", "花甲"),
    "蛋": ("鸡蛋", "鸭蛋", "鹌鹑蛋", "蛋清", "蛋黄", "蛋液", "皮蛋", "咸蛋"),
    "豆腐": ("豆腐", "豆干", "豆皮", "腐竹", "油豆腐"),
    "蒜": ("大蒜", "蒜瓣", "蒜末", "蒜蓉", "蒜苗", "蒜苔", "蒜"),
    "西红柿": ("西红柿", "番茄", "圣女果"),
    "土豆": ("土豆", "马铃薯", "洋芋"),
    "白菜": ("白菜", "大白菜", "娃娃菜", "小白菜"),
    "茄子": ("茄子", "长茄子", "圆茄子"),
    "香菇": ("香菇", "花菇", "干香菇"),
    "蘑菇": ("蘑菇", "香菇", "口蘑", "平菇", "杏鲍菇", "金针菇", "木耳", "银耳"),
    "青菜": ("青菜", "小白菜", "油菜", "菠菜", "生菜", "空心菜", "茼蒿", "上海青"),
    "豆角": ("豆角", "四季豆", "豇豆"),
    "花菜": ("花菜", "菜花"),
    "萝卜": ("萝卜", "白萝卜", "青萝卜"),
    "花生": ("花生", "花生米", "花生碎", "花生酱"),
    "香菜": ("香菜", "芫荽"),
    "面": ("面条", "挂面", "拉面", "方便面", "快熟面", "意面", "意大利面",
           "拌面", "面饼", "面线", "乌冬面", "刀削面", "炒面", "烩面",
           "手擀面", "面"),
}
FAMILIES["坚果"] = tuple(dict.fromkeys(
    FAMILIES["花生"] + ("核桃", "腰果", "杏仁", "松子", "芝麻", "榛子")
))
_SYNONYMS = {
    "马铃薯": "土豆", "洋芋": "土豆",
    "番茄": "西红柿", "圣女果": "西红柿",
    "菜花": "花菜", "四季豆": "豆角", "豇豆": "豆角",
    "大白菜": "白菜", "娃娃菜": "白菜",
    "芫荽": "香菜",
}
FAMILIES["海鲜"] = tuple(dict.fromkeys(
    FAMILIES["鱼"] + FAMILIES["虾"] + FAMILIES["蟹"] + FAMILIES["贝类"]
    + ("鱿鱼", "墨鱼", "海参", "鲍鱼", "海带", "紫菜", "鱼露")
))

_SEASONING = re.compile(r"(调味料|调料|酱|汁|粉|香精|料包|油|高汤|辣椒面|花椒面|五香面)")
# 「鱼香肉丝」没有鱼；「蟹味菇」不是蟹。名字层面的假阳性要单独拦住。
_FALSE_FISH = ("鱼香", "蟹味菇")
# 「想吃面」是面条，不是面粉/面包/面筋；淀粉也不算。
_FALSE_NOODLE = ("面包", "面粉", "面筋", "淀粉", "白面")
_SUFFIX = re.compile(r"(?:的)?(?:用量为|用量|量)$")


def normalize(name: str) -> str:
    s = str(name or "").strip().lstrip("- ").strip()
    s = re.sub(r"\s+", "", s)
    return _SUFFIX.sub("", s)


def canonicalize(text: str) -> str:
    """菜名/问句的别名归一，只用于「是不是同一道菜」的精确匹配。

    「番茄炒蛋」和语料里的「西红柿炒鸡蛋」是同一道菜：番茄→西红柿、
    鸡蛋→蛋；归一后再做包含匹配，不动原始文本与答案。
    """
    s = normalize(text)
    for alias, target in _SYNONYMS.items():
        s = s.replace(alias, target)
    return s.replace("鸡蛋", "蛋")


def is_seasoning(name: str) -> bool:
    return bool(_SEASONING.search(normalize(name)))


def expand(term: str) -> tuple[str, ...]:
    """族名展开为成员；具体食材只返回自身（问牛腩时不扩大到全部牛肉）。"""
    t = normalize(term)
    key = _SYNONYMS.get(t, t)
    if key in FAMILIES:
        return FAMILIES[key]
    return (t,)


def _name_matches(name: str, variants: tuple[str, ...], family: str) -> bool:
    n = normalize(name)
    if any(f in n for f in _FALSE_FISH) and family in ("鱼", "海鲜"):
        return False
    if any(f in n for f in _FALSE_NOODLE) and family == "面":
        return False
    return any(v and v in n for v in variants)


def has_ingredient(names: list[str], term: str, *, include_seasoning: bool = False) -> bool:
    """这道菜的用料里是否有 term。

    include_seasoning=False 时跳过调味料/酱/粉/油：算「牛肉菜」不能靠
    「黑椒混合牛排调味料」；但过敏过滤要把它算上，所以忌口检查传 True。
    """
    variants = expand(term)
    family = normalize(term)
    for name in names:
        if not include_seasoning and is_seasoning(name):
            continue
        if _name_matches(name, variants, family):
            return True
    return False


def dish_satisfies(recipe: dict, filters: Filters) -> bool:
    """确定性校验一道菜是否满足硬约束（judge 放行后再兜一层）。"""
    names = [str(i.get("name") or "") for i in (recipe.get("ingredients") or [])]
    if filters.exclude_ingredients:
        # 忌口不能只看用料表：香煎五花肉用料里没写蒜，步骤却要「两瓣拍扁的大蒜」。
        # 按用料/步骤/贴士逐段查，宁可错杀也不把用户明确不吃的东西端上去。
        segments = list(names)
        segments += [str(s.get("action") or "") for s in (recipe.get("steps") or [])]
        segments += [str(t) for t in (recipe.get("tips") or [])]
        if any(
            has_ingredient([seg], str(ex), include_seasoning=True)
            for ex in filters.exclude_ingredients for seg in segments if seg
        ):
            return False
    if filters.include_ingredients and not any(
            has_ingredient(names, str(ing), include_seasoning=is_seasoning(str(ing)))
            for ing in filters.include_ingredients):
        return False
    cats = set(recipe.get("category") or [])
    if filters.category and not (set(filters.category) & cats):
        return False
    if filters.tools and not (set(filters.tools) & set(recipe.get("tools") or [])):
        return False
    diff = recipe.get("difficulty")
    if filters.max_difficulty and diff is not None and int(diff) > int(filters.max_difficulty):
        return False
    t = recipe.get("time_minutes")
    if filters.max_time_minutes:
        # 未知时长不能当成「满足」：20 分钟的约束里塞一道 60 分钟的菜最伤信任
        if t is None or int(t) > int(filters.max_time_minutes):
            return False
    return True
