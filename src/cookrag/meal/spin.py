"""今天吃什么：把 3–5 轮选择题变成一道可解释的随机推荐。

要点（对应方案 P3）：
1. 题库、关键词、时间档位全在 config/spin.yaml，改文案不动代码；
2. 过滤用元数据（类目 / 时间 / 食材关键词 / 过敏忌口），**排序用加权随机**，
   同样的选项每次都可能给不同的三道菜——这正是「今天吃什么」需要的随机性；
3. 用 `secrets` 级别的系统随机数，LLM 只负责说一句人话（temperature=0.95），
   不参与选菜，避免答案不稳、没法解释；
4. 三道菜的主料/类目尽量不重复，否则看起来像随手复制。
"""
from __future__ import annotations

import json
import math
import random
import re
import time

from ..common.logging import get_logger
from ..llm.client import get_llm
from ..settings import get_settings
from ..tools.recipe import _load_recipes, is_dish

log = get_logger("meal.spin")

_RNG = random.SystemRandom()


def _cfg() -> dict:
    return get_settings().spin_cfg or {}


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


def _score(r: dict, answers: dict[str, str]) -> tuple[float, list[str]]:
    cfg = _cfg()
    kw = cfg.get("keywords") or {}
    name, ings, steps = _text_of(r)
    head = _clean(f"{name} {ings}")
    blob = _clean(f"{name} {ings} {steps}")
    score = 1.0
    why: list[str] = []

    taste = answers.get("taste")
    if taste:
        words = (kw.get("taste") or {}).get(taste) or []
        n = _hit(blob, words)
        if n:
            score += 2.2 + min(1.2, 0.5 * n)
            why.append({"dim": "taste", "text": f"对上了「{taste}」的味道"})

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


def _weighted_sample(cands: list[tuple[dict, float, list[dict]]], k: int) -> list[tuple[dict, float, list[dict]]]:
    """Efraimidis–Spirakis 加权无放回抽样：同一批权重，每次抽出来的顺序不一样。"""
    keyed = []
    for item in cands:
        w = max(0.05, item[1])
        keyed.append((_RNG.random() ** (1.0 / w), item))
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


def _fallback_line(answers: dict[str, str], names: list[str]) -> str:
    mood = {"spicy": "想吃辣", "sweet": "想吃甜的", "sour": "想吃点酸的",
            "savory": "想吃得家常一点"}.get(answers.get("taste", ""), "今天想吃点好的")
    return f"骰子说：{mood}，那就 {names[0]}。另外两道留着换口味，别一次全做了。"


async def _host_lines(answers: dict, dishes: list[dict]) -> dict:
    """一句开场 + 每道菜一句吐槽（temperature=0.95，刻意不取 0，保持每次都不一样）。"""
    settings = get_settings()
    names = [d["name"] for d in dishes]
    if settings.offline_mode or not settings.llm_api_key:
        return {"opening": _fallback_line(answers, names), "lines": {}}
    brief = "；".join(
        f'{d["name"]}（{"/".join(d["category"])}，{d["time_minutes"] or "?"}分钟）' for d in dishes)
    picked = "、".join(f"{k}={v}" for k, v in answers.items())
    system = ("你是一位嘴贫但靠谱的厨房搭子。根据用户的口味选择和抽到的三道菜，"
              "写一句开场白（25 字内）和每道菜一句推荐语（20 字内，要具体到做法或口感，别空喊好吃）。"
              '只输出 JSON：{"opening":"...","lines":{"菜名":"推荐语"}}')
    user = f"用户选择：{picked}\n抽到的菜：{brief}"
    try:
        import asyncio

        # 说人话的部分不能拖住整页：8 秒拿不到就退回模板，骰子照常揭晓
        raw = await asyncio.wait_for(
            get_llm(settings).generate(system, user, temperature=0.95, fast=True), timeout=6.5)
        start, end = raw.find("{"), raw.rfind("}")
        data = json.loads(raw[start:end + 1]) if start >= 0 and end > start else {}
        opening = str(data.get("opening") or "").strip()[:40]
        lines = {str(k): str(v)[:40] for k, v in (data.get("lines") or {}).items()}
        return {"opening": opening or _fallback_line(answers, names), "lines": lines}
    except Exception as exc:  # noqa: BLE001
        log.warning("spin_llm_failed", error=str(exc)[:120])
        return {"opening": _fallback_line(answers, names), "lines": {}}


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
) -> dict:
    t0 = time.perf_counter()
    cfg = _cfg()
    k = int(cfg.get("picks") or 3)
    pool, relaxed = _collect(answers)

    # 过敏 / 确认过的忌口：直接从池子里去掉
    excludes = [str(i.get("value")) for i in (profile_items or [])
                if (i.get("status") or "active") == "active"
                and i.get("kind") in ("allergy", "dislike") and i.get("value")]
    if excludes:
        kept = []
        for r in pool:
            name, ings, _s = _text_of(r)
            blob = f"{name} {ings}"
            if any(e in blob for e in excludes):
                continue
            kept.append(r)
        pool = kept

    # 「再掷一把」时避开上一批已经端过的菜；候选不够凑齐 k 道时不硬避，
    # 否则会把用户逼到无菜可抽，此时放宽为允许重复并在前端明示。
    avoided_previous = False
    repeat_relaxed = False
    prev_ids = {str(x) for x in (exclude_ids or []) if x}
    if prev_ids:
        fresh = [r for r in pool if str(r.get("dish_id") or "") not in prev_ids]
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

    # 先留一张短名单再抽：短名单保证「端上来的都还算对症」，抽签保证「每次都不一样」。
    scored.sort(key=lambda x: -x[1])
    short = scored[:max(12, k * 5)]
    picked = _weighted_sample(short, k)
    dishes = []
    for r, s, why in picked:
        ings = [str(i.get("name", "")) for i in r.get("ingredients") or []][:5]
        dishes.append({
            "dish_id": r["dish_id"],
            "name": r.get("display_name") or r.get("name"),
            "category": r.get("category") or [],
            "time_minutes": r.get("time_minutes"),
            "difficulty": r.get("difficulty"),
            "ingredients": ings,
            "why": why[:3],
            "weight": round(s, 2),
            "source": _source_of(r),
        })

    host = await _host_lines(answers, dishes)
    for d in dishes:
        d["line"] = host["lines"].get(d["name"]) or ""

    return {
        "dice": _RNG.randint(1, 6),
        "answers": answers,
        "opening": host["opening"],
        "dishes": dishes,
        "excluded": excludes,
        "relaxed": relaxed,
        "avoided_previous": avoided_previous,
        "repeat_relaxed": repeat_relaxed,
        "pool_size": len(pool),
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "seed_note": "每次随机抽样，同样的选项也可能抽到不同的菜",
    }