"""主分类器（P2）：FastText 打头 → LLM 复核（最多 3 次重试）→ 规则兜底。

分工：
- FastText 负责「第一眼」：快、便宜、可离线；
- LLM 负责「验收」：判对不对，不对就换策略再判，最多 3 次；
- 3 次不收敛 → 承认没听懂，给可点选项（不硬猜）。
"""
from __future__ import annotations

import json
import re

from ..common.logging import get_logger
from ..common.models import Entities, IntentResult, IntentType
from ..settings import get_settings
from . import fasttext_model
from . import verify as verify_mod
from .lexicon import infer_flavors

log = get_logger("intent")

_DETAIL = re.compile(
    r"(怎么做|做法|步骤|教程|怎么炒|怎么煮|教我做|如何做|怎么做菜|的做法|"
    r"怎么(?:调|炸|炖|煎|蒸|切|处理|把握))")
_PORTION = re.compile(
    r"(\d+)\s*个?\s*(?:人份|人吃|人)|做给\s*(\d+)\s*个?\s*(?:人份|人)|"
    r"够\s*(\d+)\s*个?\s*(?:人份|人)|分量|翻倍|减半")
_SUBSTITUTE = re.compile(
    r"(代替|替代|替换|没有.{1,6}(可以用|怎么办|怎么弄|用什么)|"
    r"(没有|没了|用完|用光).{0,8}(替|换|拿什么|用什么)|"
    r"用什么.{0,4}代替|能?用.{1,8}(代替|换)|换成)")
# 长期偏好/忌口：必须带「记住/以后/记一下/我对X过敏」这类明确信号，避免把普通做菜问句记成偏好
_PREFERENCE = re.compile(
    r"(记一下|记住|帮我记|以后.{0,8}(别|不要|少放|多放|不放)|"
    r"我(?:对|吃).{1,6}过敏|我(?:的)?口味|我吃素|我吃斋|我(?:喜欢|爱吃|不吃|受不了|讨厌)|"
    # 「我家孩子不吃辣」「家里人少吃油」——主语不是「我」，但同样是长期偏好
    r"(?:我家|家里|家人|孩子|老婆|老公|爸妈)[^，。；]{0,6}(?:不吃|不喜欢|吃不了|少|忌|过敏))")
# 注意：不含「吃什么」，避免「今晚吃什么」被误判为配餐（三餐吃什么靠「三餐」命中）
_MEALPLAN = re.compile(r"(一周|一日|三餐|三菜一汤|两菜一汤|几菜几汤|减脂餐|食谱|套餐|安排|菜单|"
                       r"先做.{0,3}(哪|什么|啥)|顺序|怎么排|排得开|时间安排|"
                       r"[一二两三四五六\d]\s*荤.{0,8}?[一二两三四五六\d]\s*素|"
                       r"[一二两三四五六\d]\s*菜.{0,4}[一二两三四五六\d]\s*汤)")
_KNOWLEDGE = re.compile(r"(为什么|怎么判断|油温|技巧|原理|如何挑|怎么选|区别|怎么让|怎样让|怎么才|更嫩|更脆|更香|"
                        r"焯水|解冻|复热|冷藏|冷冻|保存|生熟|交叉污染|食品安全|案板|"
                        r"保鲜|储存|存放|蔫|变质|坏掉|发霉|串味|纯素|蛋奶素|素食|"
                        r"睡眠|失眠|咖啡因|提神|外出吃饭|下馆子|餐馆|误食|食物中毒|中毒|"
                        r"放多少|要放多少|放几克|多少(盐|糖|油|克))")
# 「怎么用微波炉 / 烤箱怎么使用」这类问厨具用法的句子，规则直接判知识题，
# 不再让 FastText 的低置信 out_of_scope 和 LLM 复核来回改判。
_USAGE = re.compile(r"(怎么用|怎样用|如何使用|怎么使用|用法|怎么操作|使用说明|"
                    r"怎么加热|怎么清洁|怎么清洗|怎么预热)")
# 「想吃红烧肉」「来点下饭菜」这类明确的想吃/要菜意愿，即使菜名不在库里也是推荐需求
_CRAVING = re.compile(r"(想吃|要吃|想来|来点|来个|想吃点|做点|整点)")
# 「想吃牛肉」里的牛肉是食材，不是菜名。原来只认「有/用/加」，这类渴望句
# 就抽不到食材，检索退化成泛推荐。
_CRAVING_ING = re.compile(r"(?:想吃点|想吃|要吃|想来|来点|来个|做点|整点)\s*([一-龥]{1,8})")
# 「我对花生过敏，还能吃宫保鸡丁吗」：菜名 + 能不能吃是做法/成分问题，
# 不是要我把过敏记进长期画像。
_FOOD_ASK = re.compile(r"(还能吃|能吃|可以吃|能不能吃|适合我吃|适不适合我|能不能做|辣不辣|好吃吗)")
# 「用我有的食材能做什么」：食材驱动找菜，命中就不该被判成库外问题
_INGREDIENT_ASK = re.compile(
    r"((有|用|拿|剩|只剩|家里有|我有).{0,10}(能做什么|做点什么|做什么|能做啥|可以做|有啥做))")
_TIME = re.compile(r"(\d+|[一二两三四五六七八九十]{1,3})\s*(?:个)?\s*(分钟|小时|钟头)")
_HALF_HOUR = re.compile(r"半\s*(?:个)?\s*(?:小时|钟头)")
_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
# 厨具约束：「只有烤箱没有炒锅」要落到检索过滤，否则会推荐需要炒锅的菜。
_TOOL_WORDS = {
    "烤箱": ("烤箱",),
    "空气炸锅": ("空气炸锅",),
    "微波炉": ("微波炉", "微波"),
    "电饭煲": ("电饭煲", "电饭锅"),
    "高压锅": ("高压锅", "压力锅"),
    "炒锅": ("炒锅",),
    "平底锅": ("平底锅",),
    "蒸锅": ("蒸锅",),
}
_TOOL_NAME_SET = {w for words in _TOOL_WORDS.values() for w in words}


def _cn_number(text: str) -> int | None:
    """「四十五」「两」这类中文数量词转整数（用户说「一小时内」比「60 分钟」常见）。"""
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if "十" in text:
        left, _, right = text.partition("十")
        tens = _CN_DIGIT.get(left, 1) if left else 1
        ones = _CN_DIGIT.get(right, 0) if right else 0
        return tens * 10 + ones
    return _CN_DIGIT.get(text)
# 「X怎么做 / X的做法」——用来把被模糊匹配截断的菜名（「韩式」）补回完整名词短语
_DISH_Q = re.compile(r"^(.{2,10}?)(?:怎么做|咋做|的做法|做法|怎么烧|怎么炒|怎么煮|怎么炖|怎么蒸)")
_NAME_STOPS = {"怎么", "什么", "哪些", "做法", "步骤", "教程", "可以", "没有", "代替",
               "替代", "多少", "一人", "人份", "安排", "食谱", "套餐", "菜单"}

# 复核时只要落在「做菜」这一侧，就不算没听懂。实测 recipe_detail 与
# knowledge_query 会被 LLM 来回改判：「第一次做酸辣土豆丝，怎么操作安全一点」
# 一遍判做法、一遍判技巧、一遍又改回做法，3 次不收敛后被追问拦截，
# 可这句话的意思极其清楚。同类互改要就地收敛，只有「不是做菜问题」才是实质分歧。
_COOKING_LABELS = {
    IntentType.RECIPE_RECOMMEND, IntentType.RECIPE_DETAIL,
    IntentType.INGREDIENT_SUBSTITUTE, IntentType.PORTION_CALC,
    IntentType.MEAL_PLAN, IntentType.KNOWLEDGE_QUERY, IntentType.PREFERENCE_UPDATE,
}
# 真正的「任务」意图：偏好更新只是附带动作，不能顶掉这些。
_TASK_LABELS = _COOKING_LABELS - {IntentType.PREFERENCE_UPDATE}
_TASK_ASK = re.compile(
    r"(怎么配|配一?下|推荐|做点|做一?道|来一?道|安排|菜单|三餐|几菜几汤|"
    r"[一二两三四五六\d]\s*荤|[一二两三四五六\d]\s*菜)")

_NAMES: set[str] | None = None

# 意图只在这一小段里就能看出来；长句（多个子问题）整句送 FastText 会掉到 0.1 置信度，
# 被当成「意图不明」直接走全通道。所以只把主句喂给分类器，规则仍看整句。
_CLAUSE_SPLIT = re.compile(r"[，,。；;！!？?]")
_HEAD_SIGNAL = re.compile(r"(怎么|如何|想|要|能|可以|有没有|帮我|推荐|替|换|吃|做|份)")
_ING_CUT = re.compile(r"(有没有|没有|推荐|菜品|能|可以|做什么|做点|怎么做|咋做|做个|做|什么|怎|哪|多少|吗|呢|区别|好$)")
_ING_JUNK = {"拿", "用", "有", "加", "放", "吃", "做", "换", "替", "了", "的", "盐量",
             "什么", "啥", "哪些", "区别", "没有", "有没有", "推荐", "推荐菜", "菜品", "吃点"}
# 泛食材词：它们是食材不是菜名。精确菜名（如「牛排」）仍走第一步的精确匹配。
_GENERIC_FOOD = {"牛肉", "猪肉", "鸡肉", "羊肉", "鸭肉", "鱼肉", "海鲜", "肉",
                 "菜", "蔬菜", "蛋", "牛", "猪", "鸡", "羊", "鸭", "鱼", "虾"}
# 「有收汁火候怎么把握」这类会抽出「收汁火候」——不是食材，是做法名
_ING_JUNK_SUB = ("火候", "时间", "顺序", "步骤", "方法", "比例", "技巧", "口感", "味道",
                 "卖相", "效果", "问题", "做法", "作用", "影响", "区别", "细节",
                 # 「要有荤有素」「看着体面」「像样」是形容整桌菜的，不是食材
                 "荤", "素", "体面", "像样", "看着", "一顿", "顿饭",
                 # 「家里有小孩也能吃」同理：说的是吃饭的人，不是食材
                 "小孩", "孩子", "家人", "老人", "客人")


def _clean_ingredient(part: str) -> str:
    """把「什么区别」「了拿什么替」这类问句碎片从食材里剔掉。

    原来的正则会从「有…」一路吞到句尾，长问句（"焯水和直接下锅比有什么区别"）
    就抽出 "什么区别"，has_ingredients 变 True，图谱通道被无谓地拉进来。
    """
    p = part.strip().lstrip("了的和与跟及")
    if p.startswith(("没有", "有没有")):
        return ""
    m = _ING_CUT.search(p)
    if m:
        p = p[: m.start()]
    p = p.strip()
    # 鱼/虾/蟹/蛋这类单字食材也要能进过滤器；junk 集会把「了/的/有」挡掉
    if not (1 <= len(p) <= 6):
        return ""
    if p in _ING_JUNK or any(ch.isdigit() for ch in p):
        return ""
    if any(s in p for s in _ING_JUNK_SUB):
        return ""
    return p


def _head_clause(query: str) -> str:
    q = (query or "").strip()
    if len(q) <= 20:
        return q
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(q) if p.strip()]
    for p in parts:
        if len(p) <= 20 and _HEAD_SIGNAL.search(p):
            return p
    return (parts[0] if parts else q)[:24]

# 规则能给出确定性判断的意图：与 FastText 冲突时优先规则
_RULE_STRONG = (IntentType.INGREDIENT_SUBSTITUTE, IntentType.PORTION_CALC,
                IntentType.MEAL_PLAN, IntentType.PREFERENCE_UPDATE,
                IntentType.KNOWLEDGE_QUERY)


def _match_dish_name(query: str, names: set[str]) -> str | None:
    # 0) 问句是「X怎么做 / X的做法」时，X 就是用户点名的菜，优先原样取用。
    #    否则会退回库里最接近的短名：「惠灵顿牛排」被截成「牛排」、「韩式炸鸡」被截成「韩式」，
    #    后面「库里有没有这道菜」的判定就全错了。
    m = _DISH_Q.match(query)
    term = (m.group(1).strip() if m else "")
    if len(term) >= 2 and not term.startswith(("这", "那", "它")):
        if term not in _TOOL_NAME_SET:
            return term
    # 1) 精确：已知菜名是 query 的子串（取最长）
    for name in sorted(names, key=len, reverse=True):
        if name and name in query:
            return name
    # 2) 模糊：query 的子串出现在某菜名里——用户词是菜名的一部分（如「红烧肉」命中「南派红烧肉」）
    #    但不能把食材词当菜名：「牛肉」是「孜然牛肉」的子串，却只是食材。
    best = ""
    for i in range(len(query)):
        for j in range(i + 2, min(i + 8, len(query) + 1)):
            sub = query[i:j]
            if len(sub) < 3 or sub in _NAME_STOPS or sub in _GENERIC_FOOD:
                continue
            if sub in _TOOL_NAME_SET or _is_ingredient_name(sub):
                continue
            if any(sub in n for n in names):
                if len(sub) > len(best):
                    best = sub
    return best or None


def _clean_exclusion(part: str) -> str:
    """忌口词单独处理：可以只有 1 个字（「辣」），且要砍掉后面的问句尾巴。

    「不吃辣能做什么」原样存成 "辣能做什么"，会让过滤条件彻底失效。
    """
    p = part.strip().lstrip("了的和与跟及")
    m = _ING_CUT.search(p)
    if m:
        p = p[: m.start()]
    p = p.strip()
    if not (1 <= len(p) <= 6) or p in _ING_JUNK:
        return ""
    return p


def _load_dish_names() -> set[str]:
    """从 recipes.jsonl 加载菜名用于实体匹配（数据驱动，不硬编码）。

    只收「真菜」：tips/ 目录下是「如何选择现在吃什么」这类知识块，
    把它们的标题当菜名会让「今天吃什么」误命中菜品实体。
    """
    path = get_settings().processed_dir / "recipes.jsonl"
    names: set[str] = set()
    if not path.exists():
        return names
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "tips" in (r.get("category") or []):
                continue
            if not (r.get("steps") or r.get("ingredients")):
                continue
            names.add(r.get("display_name", ""))
            names.add(r.get("name", ""))
    return {n for n in names if n}


_ING_NAMES: set[str] | None = None


def _load_ingredient_names() -> set[str]:
    """语料里的食材名，用于区分「食材」和「菜名」。

    「牛肉」是「孜然牛肉」的子串，模糊匹配会把它当菜名；有了这份词表，
    模糊分支就能跳过食材词，把牛肉留到 include_ingredients 里。
    """
    global _ING_NAMES
    if _ING_NAMES is not None:
        return _ING_NAMES
    from ..retrieval.ingredient_family import normalize

    path = get_settings().processed_dir / "recipes.jsonl"
    out: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for i in r.get("ingredients") or []:
                    n = normalize(i.get("name") or "")
                    if 1 <= len(n) <= 6:
                        out.add(n)
    _ING_NAMES = out
    return out


def _is_ingredient_name(term: str) -> bool:
    from ..retrieval.ingredient_family import normalize

    t = normalize(term)
    if not t:
        return False
    known = _load_ingredient_names()
    return t in known or any(t in k for k in known if len(k) >= len(t))


_KNOWLEDGE_NAMES: set[str] | None = None


def _load_knowledge_names() -> set[str]:
    """tips/ 知识文档的标题（微波炉、烤箱…），供「怎么用 X」这类用法问句做锚定。"""
    global _KNOWLEDGE_NAMES
    if _KNOWLEDGE_NAMES is not None:
        return _KNOWLEDGE_NAMES
    path = get_settings().processed_dir / "recipes.jsonl"
    names: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "tips" not in (r.get("category") or []):
                    continue
                names.add(r.get("display_name", ""))
                names.add(r.get("name", ""))
    _KNOWLEDGE_NAMES = {n for n in names if len(n) >= 2}
    return _KNOWLEDGE_NAMES


def _extract_entities(query: str, dish_names: set[str]) -> Entities:
    ent = Entities()
    ent.dish_name = _match_dish_name(query, dish_names)
    # 模糊匹配仍可能把食材当菜名（词表之外的写法）；命中食材就转回食材条件，
    # 不能直接丢掉——丢掉就等于整句没有「牛肉」约束。
    if ent.dish_name and ent.dish_name not in dish_names \
            and _is_ingredient_name(ent.dish_name):
        ent.ingredients.append(ent.dish_name)
        ent.dish_name = None
    m = _PORTION.search(query)
    if m:
        for g in m.groups():
            if g and g.isdigit():
                ent.servings = int(g)
                break
    if ent.servings is None:
        # 「做两人份」：中文数字此前不进 servings，份量题直接报「需要菜名和人数」
        m2 = re.search(r"([一二两三四五六七八九十])\s*个?\s*(?:人份|人吃|人|口人)", query) \
            or re.search(r"一家\s*([一二两三四五六七八九十])\s*口", query)
        if m2:
            ent.servings = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
                            "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}[m2.group(1)]
    if _HALF_HOUR.search(query):
        ent.time_limit = 30
    else:
        m = _TIME.search(query)
        n = _cn_number(m.group(1)) if m else None
        if m and n:
            ent.time_limit = n * 60 if m.group(2) in ("小时", "钟头") else n
    # 「要不要焯水」是正反问，不是忌口；「要不要」里的「不要」不能抽成 exclude。
    for m in re.finditer(r"(?<!要)(?:不要|不放|不吃|忌)([一-龥]{1,6})", query):
        word = _clean_exclusion(m.group(1))
        if word:
            ent.exclusions.append(word)
    # 「花生过敏」「对海鲜过敏」是硬约束，不能只在答案里提一句
    for m in re.finditer(r"(?:对)?([一-龥]{1,6})过敏", query):
        word = _clean_exclusion(m.group(1))
        if word and word not in ent.exclusions:
            ent.exclusions.append(word)
    for m in _CRAVING_ING.finditer(query):
        part = _clean_ingredient(m.group(1))
        if part and _is_ingredient_name(part) and part not in ent.ingredients:
            ent.ingredients.append(part)
    m = re.search(r"(?:有(?!没有|没)|用|加|要(?!不要|不想|要不|要是))"
                  r"([一-龥、，,和与跟及]{1,20})", query)
    if m:
        for part in re.split(r"[、，,和与跟及]", m.group(1)):
            part = _clean_ingredient(part)
            # 「有五花肉和土豆，不吃辣」会把「不吃辣」吞进食材，这里按忌口信号剔掉
            if not part or part in ent.exclusions:
                continue
            if re.search(r"(不|别|忌|少|免)", part):
                continue
            # 「三菜一汤，其中一道要牛肉」：要字后面只收语料里真实存在的食材，
            # 避免把「一份」「那个」也塞进 include_ingredients。
            if not _is_ingredient_name(part):
                continue
            ent.ingredients.append(part)
    for tool, words in _TOOL_WORDS.items():
        for w in words:
            i = query.find(w)
            if i < 0:
                continue
            if re.search(r"(没有|没|无|不用|别用)$", query[max(0, i - 3):i]):
                continue
            # 只有表达「只能/仅有」时才当硬过滤；「前一晚做好，微波炉热」只是做法，
            # 不能把候选锁死到带微波炉标签的菜。
            if not re.search(r"(只有|只用|仅用|光用|家里有|手头有|厨房有).{0,4}$",
                             query[max(0, i - 8):i]):
                continue
            if tool not in ent.tools:
                ent.tools.append(tool)
            break
    flavors = infer_flavors(query)
    ent.flavor = flavors or None
    return ent


def classify_rule(query: str, dish_names: set[str] | None = None) -> IntentResult:
    names = dish_names if dish_names is not None else _load_dish_names()
    ent = _extract_entities(query, names)
    # 「孩子不吃辣」这类句子既像偏好又像配餐约束：同时出现席面/替换/份量这类
    # 明确任务时，偏好只是附带约束，不能把整句判成 preference_update 丢掉任务。
    task_signal = (_MEALPLAN.search(query) or _SUBSTITUTE.search(query)
                   or _PORTION.search(query) or _TASK_ASK.search(query))
    food_q = bool(ent.dish_name and _FOOD_ASK.search(query))
    if _PREFERENCE.search(query) and not task_signal and not food_q:
        return IntentResult(type=IntentType.PREFERENCE_UPDATE, confidence=0.8, entities=ent)
    if _SUBSTITUTE.search(query):
        return IntentResult(type=IntentType.INGREDIENT_SUBSTITUTE, confidence=0.8, entities=ent)
    # 菜名 + 具体技法追问（怎么调汁/怎么处理）优先按单菜做法回答；
    # 「顺序」「火候」这些词也会命中配餐规则，不能反客为主。
    if ent.dish_name and _DETAIL.search(query):
        return IntentResult(type=IntentType.RECIPE_DETAIL, confidence=0.85, entities=ent)
    if _MEALPLAN.search(query):
        return IntentResult(type=IntentType.MEAL_PLAN, confidence=0.75, entities=ent)
    if _PORTION.search(query):
        return IntentResult(type=IntentType.PORTION_CALC, confidence=0.8, entities=ent)
    # 「有鸡腿肉、酸奶能做什么」——用现有食材找菜，是推荐而不是库外问题
    if _INGREDIENT_ASK.search(query):
        return IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.78, entities=ent)
    # 「怎么用微波炉」：问的是知识文档里的厨具用法，不是推荐菜，也不是库外闲聊
    if _USAGE.search(query) and any(n in query for n in _load_knowledge_names()):
        return IntentResult(type=IntentType.KNOWLEDGE_QUERY, confidence=0.86, entities=ent)
    if ent.dish_name and _FOOD_ASK.search(query):
        # 「我对花生过敏，还能吃宫保鸡丁吗」要按这道菜的实际用料回答（含花生 150g）
        return IntentResult(type=IntentType.RECIPE_DETAIL, confidence=0.8, entities=ent)
    if _KNOWLEDGE.search(query):
        return IntentResult(type=IntentType.KNOWLEDGE_QUERY, confidence=0.7, entities=ent)
    if _CRAVING.search(query):
        return IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.78, entities=ent)
    return IntentResult(type=IntentType.RECIPE_RECOMMEND, confidence=0.6, entities=ent)


def classify_full(query: str, dish_names: set[str] | None = None) -> IntentResult:
    """规则版完整入口（离线/回退路径）。"""
    from .screen import screen
    hit = screen(query)
    if hit is not None:
        return hit
    return classify_rule(query, dish_names)


def _valid_intent(name: str) -> IntentType | None:
    try:
        return IntentType(name)
    except ValueError:
        return None


class IntentRouter:
    """FastText → LLM 复核（≤3 次）→ 规则兜底。"""

    def __init__(self) -> None:
        self._names = _load_dish_names()
        self._names_mtime = self._recipes_mtime()
        self.last_trace: list[dict] = []

    @staticmethod
    def _recipes_mtime() -> float:
        try:
            p = get_settings().processed_dir / "recipes.jsonl"
            return p.stat().st_mtime if p.exists() else 0.0
        except OSError:
            return 0.0

    def reload_names(self) -> None:
        self._names = _load_dish_names()
        self._names_mtime = self._recipes_mtime()

    async def route(self, query: str, verify: bool | None = None) -> IntentResult:
        self.last_trace = []
        s = get_settings()
        offline = s.offline_mode
        # recipes.jsonl 更新（重新入库）后自动重载菜名表，避免重启服务才认识新菜
        mtime = self._recipes_mtime()
        if mtime and mtime != self._names_mtime:
            self.reload_names()
        ent = _extract_entities(query, self._names)

        from .screen import screen
        screened = screen(query)

        label, conf, margin = "", 0.0, 0.0
        cands: list[tuple[str, float]] = []
        head = _head_clause(query)
        if not offline:
            label, conf, margin, cands = fasttext_model.predict(head)

        if screened is not None:
            result = screened.model_copy(deep=True)
            result.entities = ent if not result.entities.ingredients else result.entities
            result.source = "rule"
            result.fasttext_conf = conf or None
            result.margin = margin or None
            self.last_trace.append({"span": "intent_ft", "data": {
                "label": label or "screen", "conf": round(conf, 3), "margin": round(margin, 3),
                "source": "screen"}})
            return result

        base = classify_rule(query, self._names)
        it = _valid_intent(label) if label else None
        # DECISION: 结构化规则（替换/份量/配餐/偏好/明确菜名+做法）命中的是硬约束，
        # FastText 只学了 371 条样本，遇到「3人吃」「别放味精」这类句式容易一律判 out_of_scope；
        # 这类冲突以规则为准，其余情况以 FastText 为准。
        structural = base.type in _RULE_STRONG and base.confidence >= 0.75
        craving = base.type == IntentType.RECIPE_RECOMMEND and bool(
            _CRAVING.search(query) or _INGREDIENT_ASK.search(query))
        if it is not None and not structural and not craving:
            # FastText 只在有把握时覆盖规则。实测「菜谱老写焯水…」被 FastText 以
            # 0.226 判成 out_of_scope，规则则认得出是知识题；一旦 LLM 复核不可用
            # （限流/欠费），低置信覆盖会把整句拒成「超出菜谱范围」。
            if conf >= 0.4 or base.type in (IntentType.OUT_OF_SCOPE, IntentType.CHITCHAT):
                base.type = it
                base.confidence = conf
                base.source = "fasttext"
            else:
                base.source = "rule"
        else:
            base.source = "rule"

        result = IntentResult(type=base.type, confidence=base.confidence, entities=ent,
                              source=base.source, fasttext_conf=conf or None,
                              margin=margin or None)
        self.last_trace.append({"span": "intent_ft", "data": {
            "label": result.type.value, "conf": round(conf, 3), "margin": round(margin, 3),
            "input": head if head != query else None,
            "candidates": [{"label": c, "p": round(p, 3)} for c, p in cands],
            "uncertain": bool(conf < 0.55 or margin < 0.15),
            "source": result.source}})

        max_retries = int(getattr(s, "intent_max_retries", 3))
        enable = bool(getattr(s, "intent_verify_enabled", True)) and not offline
        if verify is False:
            enable = False
        # DECISION: 规则已经命中硬约束（替换/份量/配餐/偏好/想吃）时不再送 LLM 复核。
        # 实测 LLM 复核会把「地三鲜2人份」改成 recipe_detail、「想吃杀猪菜」改成 out_of_scope，
        # 属于用模糊模型覆盖确定性规则，直接跳过；省一次调用也顺带降延迟。
        if structural or craving:
            enable = False
        uncertain = conf < 0.55 or margin < 0.15
        chain: list[dict] = []

        if enable:
            for attempt in range(1, max_retries + 1):
                v = await verify_mod.verify_once(query, result.type, result.confidence,
                                                 result.entities.model_dump(), attempt,
                                                 offline=offline)
                if not v:
                    chain.append({"attempt": attempt, "skipped": True})
                    self.last_trace.append({"span": "intent_verify", "data": {
                        "attempt": attempt, "skipped": True}})
                    break
                target = _valid_intent(str(v.get("intent") or ""))
                agree = bool(v.get("correct")) and target == result.type
                chain.append({"attempt": attempt, "llm": v.get("intent"),
                              "correct": bool(v.get("correct")),
                              "reason": str(v.get("reason") or "")[:80]})
                self.last_trace.append({"span": "intent_verify", "data": {
                    "attempt": attempt, "ft": result.type.value,
                    "llm": (target.value if target else v.get("intent")),
                    "agreed": agree,
                    "confidence": round(float(v.get("confidence") or 0.0), 3),
                    "reason": str(v.get("reason") or "")[:100]}})
                if agree:
                    result.confidence = max(result.confidence, float(v.get("confidence") or 0.0))
                    result.source = "llm" if result.source != "rule" else "rule"
                    result.attempts = attempt - 1
                    break
                if (result.type == IntentType.RECIPE_DETAIL and result.entities.dish_name
                        and target in (IntentType.INGREDIENT_SUBSTITUTE,
                                       IntentType.KNOWLEDGE_QUERY)
                        and _FOOD_ASK.search(query)):
                    # 「我对花生过敏，还能吃宫保鸡丁吗」：LLM 看「过敏」判成替代/知识，
                    # 但必须按这道菜的原文用料回答含不含花生——保持做法类，别去查替代边。
                    self.last_trace.append({"span": "intent_settle", "data": {
                        "attempt": attempt, "before": result.type.value,
                        "after": target.value, "reason": "keep_dish_question"}})
                    result.attempts = attempt
                    break
                if (result.type == IntentType.MEAL_PLAN
                        and target in (IntentType.KNOWLEDGE_QUERY,
                                       IntentType.RECIPE_RECOMMEND,
                                       IntentType.RECIPE_DETAIL)
                        and _MEALPLAN.search(query)):
                    # 「我到家先做哪个比较省时间」：LLM 判成流程技巧，但规则已识别
                    # 配餐/排程信号；改判后丢了套餐上下文，答案会说不认识上一轮的两道菜。
                    self.last_trace.append({"span": "intent_settle", "data": {
                        "attempt": attempt, "before": result.type.value,
                        "after": target.value, "reason": "keep_mealplan"}})
                    result.attempts = attempt
                    break
                if (target == IntentType.OUT_OF_SCOPE and result.type in _TASK_LABELS
                        and _KNOWLEDGE.search(query)):
                    # 「晚上喝一杯会不会影响睡眠」：规则已按饮食知识命中，LLM 看
                    # 「健康生活」判库外；本地没有资料时应如实说明，而不是拒答。
                    self.last_trace.append({"span": "intent_settle", "data": {
                        "attempt": attempt, "before": result.type.value,
                        "after": target.value, "reason": "keep_knowledge"}})
                    result.attempts = attempt
                    break
                if (target == IntentType.MEAL_PLAN
                        and result.type in (IntentType.RECIPE_RECOMMEND,
                                            IntentType.RECIPE_DETAIL,
                                            IntentType.KNOWLEDGE_QUERY)
                        and not _MEALPLAN.search(query)):
                    # 「周末在家吃火锅，底料和配菜怎么准备」「凉菜先上哪几道」：
                    # LLM 看到「一套/几道」就判成套安排，但规则没有配餐信号。
                    # meal_plan 会给出一日三餐（蛋炒饭/牛奶燕麦），答非所问。
                    self.last_trace.append({"span": "intent_settle", "data": {
                        "attempt": attempt, "before": result.type.value,
                        "after": target.value, "reason": "keep_non_mealplan"}})
                    result.attempts = attempt
                    break
                if (target == IntentType.PREFERENCE_UPDATE and result.type in _TASK_LABELS
                        and (_TASK_ASK.search(query) or result.entities.dish_name
                             or (re.search(r"(吗|？|\?|该不该|要不要|需不需要)", query)
                                 and not re.search(r"(记住|记一下|帮我记|记下)", query)))):
                    # 「孩子不吃辣，怎么配两荤一素一汤」：LLM 看到忌口就判偏好更新，
                    # 但用户要的是配餐。偏好会在回答后自动落库，任务不能被顶掉。
                    self.last_trace.append({"span": "intent_settle", "data": {
                        "attempt": attempt, "before": result.type.value,
                        "after": target.value, "reason": "keep_task"}})
                    result.attempts = attempt
                    break
                if target is not None and target != result.type:
                    prev = result.type
                    self.last_trace.append({"span": "intent_retry", "data": {
                        "attempt": attempt, "before": prev.value,
                        "after": target.value,
                        "strategy": ["recheck", "recheck_strict", "pick_nearest"][min(attempt, 3) - 1]}})
                    result.type = target
                    result.confidence = float(v.get("confidence") or 0.5)
                    result.source = "llm"
                    # 两边都在「做菜」一侧就是同类互改（做法↔技巧↔推荐），取 LLM 的判定
                    # 就地收敛。继续按原样循环只会 A→B→A 来回摆，最后被误判成没听懂。
                    if target in _COOKING_LABELS:
                        self.last_trace.append({"span": "intent_settle", "data": {
                            "attempt": attempt, "before": prev.value, "after": target.value,
                            "reason": "both_cooking" if prev in _COOKING_LABELS else "llm_cooking"}})
                        result.attempts = attempt
                        break
                    # 「不是做菜问题」只认一次可能是 LLM 走眼，留给下一轮复核；
                    # 上一轮本来就判成非做菜，说明两边一致，直接采纳。
                    if prev not in _COOKING_LABELS or attempt == max_retries:
                        result.attempts = attempt
                        break
                result.attempts = attempt
                if attempt == max_retries:
                    result.unclear = True
            result.verify_chain = chain
            if result.unclear:
                self.last_trace.append({"span": "intent_abort", "data": {"attempts": result.attempts}})
                return verify_mod.unclear_result(result, chain)

        result.attempts = min(result.attempts, max_retries)
        result.verify_chain = chain
        if uncertain and not enable:
            result.confidence = min(result.confidence, 0.55)
        return result


