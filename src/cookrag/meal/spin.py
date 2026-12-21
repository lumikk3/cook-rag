"""今天吃什么：把 3–5 轮选择题变成一道可解释的随机推荐。

要点（对应方案 P3）：
1. 题库、关键词、时间档位全在 config/spin.yaml，改文案不动代码；
2. 过滤用元数据（类目 / 时间 / 食材关键词 / 过敏忌口），排序用加权随机；
3. 随机数按「会话 + 答案」定种子：同一会话里同样的选择必然抽到同一批菜，
   换会话或点「再掷一把」才换样，避免同一个问题问两次得到两套答案；
4. 开场白和推荐语也用同一个种子从模板里挑，不再调 LLM、不涉及 temperature；
5. 三道菜的主料/类目尽量不重复，否则看起来像随手复制。
"""
from __future__ import annotations

import hashlib
import json
import random
import time

from ..settings import get_settings
from ..tools.recipe import _load_recipes, is_dish

_RNG = random.SystemRandom()


def _cfg() -> dict:
    return get_settings().spin_cfg or {}


def _seed(session_id: str, answers: dict[str, str], exclude_ids: list[str]) -> int:
    """同一会话 + 同一组答案 → 同一颗种子；换会话或换上一把的排除项才变。"""
    payload = json.dumps(
        {"session": session_id, "answers": answers, "exclude": sorted(exclude_ids)},
        ensure_ascii=False, sort_keys=True,
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


_TASTE_LABEL = {"spicy": "辣", "sweet": "甜", "sour": "酸", "savory": "咸鲜"}


def questions() -> list[dict]:
    return _cfg().get("questions") or []


def question_ids() -> list[str]:
    return [q["id"] for q in questions()]


def _text_of(r: dict) -> tuple[str, str, str]:
    name = str(r.get("display_name") or r.get("name") or "")
    ings = " ".join(str(i.get("name", "")) + " " + str(i.get("raw", ""))
                    for i in r.get("ingredients") or [])
    steps = " ".join(str(s.get("action", "")) for s in r.get("steps") or [])
    return name, ings, steps


def _hit(text: str, words: list[str]) -> int:
    return sum(1 for w in words if w and w in text)


# 调料/别名造成的假命中：鸡蛋不是鸡肉、蒸鱼豉油不算鱼、牛奶不是牛肉、蟹味菇没有蟹。
# 匹配前先抹掉这些词，否则「想吃鸡」会端出蛋糕，「想吃牛」会端出牛奶甜糕。
_NOISE = ("鸡蛋", "鸭蛋", "鹅蛋", "鹌鹑蛋", "蛋糕", "蛋卷", "鸡精", "鸡粉", "鸡腿菇",
          "蒸鱼豉油", "鱼露", "鱼香", "蟹味菇", "牛肝菌", "牛奶", "牛油", "牛至",
          "鱼豆腐", "虾皮", "蚝油")


def _clean(text: str) -> str:
    for w in _NOISE:
        if w in text:
            text = text.replace(w, " ")
    return text


def _collect(answers: dict[str, str]) -> tuple[list[dict], list[str]]:
    """按元数据筛出候选池，返回 (候选, 放宽过的维度)。

    主料/配菜是**硬条件**：用户说想吃猪肉、想配菌菇，就不该端出鱼和鸡蛋。
    只有在条件太苛刻（候选不足）时才逐级放宽，并把放宽的维度记下来告诉前端。
    """
    cfg = _cfg()
    kw = cfg.get("keywords") or {}
    meat_words = cfg.get("meat_words") or []
    exclude_cats = set(cfg.get("exclude_categories") or [])
    time_limits = cfg.get("time_limits") or {}
    limit_key = answers.get("time") or "any"
    max_time = time_limits.get(limit_key)
    if limit_key == "any":
        max_time = None

    protein = answers.get("protein") or ""
    veg = answers.get("veg") or ""
    pwords = (kw.get("protein") or {}).get(protein) or []
    vwords = (kw.get("veg") or {}).get(veg) or []
    need_p = protein not in ("", "any", "veg") and bool(pwords)
    need_v = veg not in ("", "any") and bool(vwords)
    prefer_veg = protein == "veg"

    base: list[dict] = []
    want_sweet = answers.get("taste") == "sweet"
    for r in _load_recipes().values():
        if not is_dish(r):
            continue
        cats = set(r.get("category") or [])
        if cats & exclude_cats:
            continue
        # 甜品只有「想吃甜」时才进池，否则晚饭候选里会混进雪媚娘和蛋糕
        if "dessert" in cats and not want_sweet:
            continue
        name, ings, steps = _text_of(r)
        blob = _clean(f"{name} {ings} {steps}")
        if prefer_veg and any(w in blob for w in meat_words):
            continue
        base.append(r)

    def ok(r: dict, use_p: bool, use_v: bool) -> bool:
        name, ings, _s = _text_of(r)
        head = _clean(f"{name} {ings}")
        if use_p and not any(w in head for w in pwords):
            return False
        if use_v and not any(w in head for w in vwords):
            return False
        return True

    def with_cap(r: dict, cap: int | None) -> bool:
        if cap is None:
            return True
        t = r.get("time_minutes")
        return not t or t <= cap

    # 放宽顺序刻意把「主料」放在最后：时间不够可以忍，猪肉换成鱼就是换了一顿饭。
    combos: list[tuple[bool, bool]] = []
    if need_p and need_v:
        combos = [(True, True), (True, False), (False, False)]
    elif need_p:
        combos = [(True, False), (False, False)]
    elif need_v:
        combos = [(False, True), (False, False)]
    else:
        combos = [(False, False)]

    # 时间档位：先严格，再给两档宽限；「15 分钟内」最多宽到 45 分钟，别端出炖三小时的菜
    caps: list[int | None] = [None]
    if max_time:
        caps = [max_time, max_time * 2, max_time * 3] if limit_key == "quick" else [max_time, None]

    # 放宽顺序：主料最贵（换个主料就是换了顿饭），时间与配菜谁先让，看用户选的档位。
    # 「15 分钟内」时配菜先让、时间后让；其他档位反过来，时间先让。
    time_w = 2 if (max_time and limit_key == "quick") else 1
    veg_w = 1 if (max_time and limit_key == "quick") else 2
    ranked: list[tuple[int, bool, bool, int | None]] = []
    for use_p, use_v in combos:
        for idx, cap in enumerate(caps):
            pen = 0
            if need_p and not use_p:
                pen += 8
            if need_v and not use_v:
                pen += veg_w
            if max_time and (cap is None or cap > max_time):
                pen += time_w + idx
            ranked.append((pen, use_p, use_v, cap))
    ranked.sort(key=lambda x: x[0])

    relaxed: list[str] = []
    floor = max(6, int(cfg.get("picks") or 3) * 2)
    kept: list[dict] = []
    for _pen, use_p, use_v, cap in ranked:
        kept = [r for r in base if ok(r, use_p, use_v) and with_cap(r, cap)]
        if len(kept) >= floor:
            if need_v and not use_v:
                relaxed.append("veg")
            if need_p and not use_p:
                relaxed.append("protein")
            if max_time and (cap is None or cap > max_time):
                relaxed.append("time")
            return kept, relaxed
    return kept, relaxed


def _score(r: dict, answers: dict[str, str]) -> tuple[float, list[dict[str, str]]]:
    cfg = _cfg()
    kw = cfg.get("keywords") or {}
    name, ings, steps = _text_of(r)
    head = _clean(f"{name} {ings}")
    blob = _clean(f"{name} {ings} {steps}")
    score = 1.0
    why: list[dict[str, str]] = []

    taste = answers.get("taste")
    if taste:
        words = (kw.get("taste") or {}).get(taste) or []
        n = _hit(blob, words)
        if n:
            score += 2.2 + min(1.2, 0.5 * n)
            why.append({"dim": "taste",
                        "text": f"对上了「{_TASTE_LABEL.get(taste, taste)}」的味道"})

    protein = answers.get("protein")
    if protein:
        words = (kw.get("protein") or {}).get(protein) or []
        if protein == "veg":
            if not any(w in head for w in (cfg.get("meat_words") or [])):
                score += 3.0
                why.append({"dim": "protein", "text": "全素，正好不碰肉"})
        elif _hit(head, words):
            score += 3.4
            why.append({"dim": "protein", "text": "主料对得上"})

    veg = answers.get("veg")
    if veg and veg != "any":
        words = (kw.get("veg") or {}).get(veg) or []
        if _hit(head, words):
            score += 1.8
            why.append({"dim": "veg", "text": "配菜也对上了"})

    style = answers.get("style")
    if style:
        words = (kw.get("style") or {}).get(style) or []
        if _hit(f"{name} {steps}", words):
            score += 1.6
            why.append({"dim": "style", "text": "做法一致"})

    t = r.get("time_minutes")
    limit_key = answers.get("time") or "any"
    limits = cfg.get("time_limits") or {}
    if t and limit_key in limits and limit_key != "any":
        cap = limits[limit_key]
        if t <= cap:
            score += 1.2
            why.append({"dim": "time", "text": f"{int(t)} 分钟能搞定"})
        else:
            score -= 1.5
    return max(0.15, score), why


def _is_expired(until: object) -> bool:
    if not until:
        return False
    if isinstance(until, (int, float)):
        return float(until) < time.time()
    try:
        from datetime import UTC, datetime
        return datetime.fromisoformat(str(until)) < datetime.now(UTC)
    except ValueError:
        return False


def _split_exclusions(profile_items: list[dict] | None) -> tuple[list[str], list[str]]:
    """画像 → (硬排除, 叫停避开)。

    硬排除=active 的过敏/忌口，直接踢出候选池；
    叫停避开=muted 的词，默认也踢出，但池子不够三道时会放宽（见 spin）。
    """
    hard: list[str] = []
    muted: list[str] = []
    for i in profile_items or []:
        status = i.get("status") or "active"
        if status not in ("active", "muted"):
            continue
        value = str(i.get("value") or i.get("norm") or "")
        if not value:
            continue
        if status == "muted":
            if _is_expired(i.get("muted_until")):
                continue
            if value not in muted:
                muted.append(value)
        elif i.get("kind") in ("allergy", "dislike") and value not in hard:
            hard.append(value)
    return hard, muted


def _drop_terms(pool: list[dict], terms: list[str]) -> list[dict]:
    if not terms:
        return pool
    from ..memory.candidate import muted_match

    kept: list[dict] = []
    for r in pool:
        name, ings, _s = _text_of(r)
        if muted_match(name, f"{name} {ings}", terms):
            continue
        kept.append(r)
    return kept


def _profile_adjust(r: dict, profile_items: list[dict]) -> tuple[float, list[str]]:
    """口味画像只做加减权：确认的喜好加分，确认的忌口/过敏在筛选阶段已经排除。"""
    name, ings, _ = _text_of(r)
    blob = f"{name} {ings}"
    delta = 0.0
    notes: list[str] = []
    for it in profile_items or []:
        if (it.get("status") or "active") != "active":
            continue
        kind = it.get("kind")
        v = str(it.get("value") or "")
        if not v or v not in blob:
            continue
        if kind == "like":
            delta += 1.0
            notes.append(f"你之前说过喜欢{v}")
        elif kind == "cuisine" and v in blob:
            delta += 0.8
        elif kind == "diet" and v in blob:
            delta += 0.6
    return delta, notes


def _weighted_sample(cands: list[tuple[dict, float, list[dict]]], k: int,
                     rng: random.Random) -> list[tuple[dict, float, list[dict]]]:
    """Efraimidis–Spirakis 加权无放回抽样；rng 由会话种子决定，同一会话结果可复现。"""
    keyed = []
    for item in cands:
        w = max(0.05, item[1])
        keyed.append((rng.random() ** (1.0 / w), item))
    keyed.sort(key=lambda x: x[0], reverse=True)
    picked: list[tuple[dict, float, list[dict]]] = []
    seen_main: set[str] = set()
    seen_cat: set[str] = set()
    for _, item in keyed:
        rec = item[0]
        ings = [str(i.get("name", "")) for i in rec.get("ingredients") or []]
        main = ings[0] if ings else rec.get("display_name", "")
        cats = tuple(rec.get("category") or ())
        if main and main in seen_main:
            continue
        if cats and set(cats) <= seen_cat and len(picked) < k:
            # 类目完全相同就往后放，等至少凑出不同类目再考虑
            if len(picked) >= 1:
                continue
        picked.append(item)
        seen_main.add(main)
        seen_cat.update(cats)
        if len(picked) >= k:
            break
    if len(picked) < k:  # 多样性约束过紧时补位，宁可同类目也别少于三道
        for _, item in keyed:
            if item in picked:
                continue
            picked.append(item)
            if len(picked) >= k:
                break
    return picked


_OPENINGS = (
    "骰子说：今天{mood}，就这三道。",
    "今天{mood}，这三道正合适。",
    "想吃{mood}，那就按这三道来。",
)


def _host_lines(answers: dict, dishes: list[dict], rng: random.Random) -> dict:
    """开场白 + 每道菜一句推荐语：只用模板和种子，不调模型、不涉及 temperature。

    同一会话同样选择下 rng 相同，因此这段文案逐字可复现；换会话才换说法。
    """
    mood = _TASTE_LABEL.get(answers.get("taste", ""), "顺口")
    opening = rng.choice(_OPENINGS).format(mood=mood)
    lines: dict[str, str] = {}
    for d in dishes:
        why = [str(w.get("text") or "") for w in d.get("why") or [] if w.get("text")]
        reason = "，".join(why[:2]) or "和今天的选择对得上"
        t = f"{d['time_minutes']} 分钟" if d.get("time_minutes") else "时间不限"
        lines[d["name"]] = f"{reason}，{t}能上桌。"
    return {"opening": opening, "lines": lines}


def _source_of(r: dict) -> dict:
    path = str(r.get("source_path") or "")
    return {
        "corpus": "HowToCook（Anduin2017，MIT 许可）",
        "path": path,
        "label": f"HowToCook · {path}" if path else "HowToCook · 本地语料",
        "dish_id": r.get("dish_id"),
    }


async def spin(
    answers: dict[str, str],
    profile_items: list[dict] | None = None,
    exclude_ids: list[str] | None = None,
    session_id: str = "",
) -> dict:
    t0 = time.perf_counter()
    cfg = _cfg()
    k = int(cfg.get("picks") or 3)
    pool, relaxed = _collect(answers)

    # 会话内可复现：同一会话 + 同样答案 → 同一颗种子；没有 session 的调用保持真随机。
    prev_ids = sorted({str(x) for x in (exclude_ids or []) if x})
    seed = _seed(session_id, answers, prev_ids) if session_id else _RNG.getrandbits(64)
    rng = random.Random(seed)

    # 过敏 / 确认过的忌口：直接踢出池子；「别再提」的词也避开，但池子不够三道就放宽
    excludes, muted_terms = _split_exclusions(profile_items)
    if excludes:
        pool = _drop_terms(pool, excludes)
    mute_relaxed = False
    blocked_by_mute = 0
    if muted_terms:
        softened = _drop_terms(pool, muted_terms)
        blocked_by_mute = len(pool) - len(softened)
        if len(softened) >= k:
            pool = softened
        else:
            mute_relaxed = True

    # 「再掷一把」时避开上一批已经端过的菜；候选不够凑齐 k 道时不硬避，
    # 否则会把用户逼到无菜可抽，此时放宽为允许重复并在前端明示。
    avoided_previous = False
    repeat_relaxed = False
    if prev_ids:
        fresh = [r for r in pool if str(r.get("dish_id") or "") not in set(prev_ids)]
        if len(fresh) >= k:
            pool = fresh
            avoided_previous = True
        else:
            repeat_relaxed = True

    scored: list[tuple[dict, float, list[dict]]] = []
    for r in pool:
        s, why = _score(r, answers)
        bonus, notes = _profile_adjust(r, profile_items or [])
        for n in notes:
            why.append({"dim": "profile", "text": n})
        scored.append((r, s + bonus, why))

    # 先留一张短名单再抽：短名单保证「端上来的都还算对症」，种子决定这次抽到哪三道。
    scored.sort(key=lambda x: -x[1])
    short = scored[:max(12, k * 5)]
    picked = _weighted_sample(short, k, rng)
    dishes = []
    for r, s, why in picked:
        ing_list = [str(i.get("name", "")) for i in r.get("ingredients") or []][:5]
        dishes.append({
            "dish_id": r["dish_id"],
            "name": r.get("display_name") or r.get("name"),
            "category": r.get("category") or [],
            "time_minutes": r.get("time_minutes"),
            "difficulty": r.get("difficulty"),
            "ingredients": ing_list,
            "why": why[:3],
            "weight": round(s, 2),
            "source": _source_of(r),
        })

    host = _host_lines(answers, dishes, rng)
    for d in dishes:
        d["line"] = host["lines"].get(d["name"]) or ""

    return {
        "dice": rng.randint(1, 6),
        "answers": answers,
        "opening": host["opening"],
        "dishes": dishes,
        "excluded": excludes,
        "muted_excluded": [] if mute_relaxed else muted_terms,
        "mute_relaxed": mute_relaxed,
        "blocked_by_mute": blocked_by_mute,
        "relaxed": relaxed,
        "avoided_previous": avoided_previous,
        "repeat_relaxed": repeat_relaxed,
        "pool_size": len(pool),
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "seed_note": "同一会话同样的选择结果固定；换会话或点「再掷一把」才会变",
    }
