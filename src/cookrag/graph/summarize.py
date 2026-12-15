"""社区摘要（方案 4.5 / 决策 D2）：L1/L2 用 LLM，L0 用模板。

四条硬校验（任一不过 → 重写一次 → 仍不过就降级模板并标 `summary_degraded`）：
1. ≤150 字；
2. 至少点名 2 个成员菜名（最长优先匹配 + 掩码，避免「炒鸡蛋」⊂「西红柿炒鸡蛋」）；
3. 不出现成员外的菜名；食材也必须在社区内出现过；
4. **不出现数字+单位**——摘要里冒出「30 g」会污染全局检索与答案。

缓存：`data/processed/community_summaries.json`，键取 `community_id`（成员哈希）。
成员一变 ID 就变，缓存自然失效；`prompt_version` 变更一并失效。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from ..settings import get_settings
from . import schema
from .community import community_id

PROMPT_VERSION = "sum-v2"
MAX_CHARS = 150
_NUM_UNIT = re.compile(r"\d+\s*(g|ml|克|毫升|千克|kg|升|分钟|小时|勺)")


# ---------- 语料视图 ----------
def _load_recipes() -> dict[str, dict]:
    path = get_settings().processed_dir / "recipes.jsonl"
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["dish_id"]] = r
    return out


def _dish_names(recipes: dict[str, dict]) -> dict[str, str]:
    return {did: (r.get("display_name") or r.get("name") or did) for did, r in recipes.items()
            if "tips" not in (r.get("category") or [])}


def _ingredients(recipes: dict[str, dict], did: str) -> list[str]:
    from .normalize import norm
    return [norm(i.get("name") or "") for i in (recipes.get(did, {}).get("ingredients") or [])]


def _rep_dishes(members: list[str], recipes: dict[str, dict], top: int = 3) -> list[str]:
    """代表菜：按「用料条数 + 步骤数」取前几道（近似度中心性，离线可复现）。"""
    def score(d: str) -> tuple[int, int]:
        r = recipes.get(d, {})
        return (len(r.get("ingredients") or []), len(r.get("steps") or []))
    return sorted(members, key=lambda d: (-score(d)[0], -score(d)[1], d))[:top]


def _common_ingredients(members: list[str], recipes: dict[str, dict], top: int = 5) -> list[str]:
    cnt: Counter = Counter()
    for m in members:
        cnt.update(set(_ingredients(recipes, m)))
    return [w for w, _ in cnt.most_common(top) if w]


# ---------- 校验 ----------
def validate(text: str, members: list[str], names: dict[str, str],
             member_ings: set[str], all_names: dict[str, str],
             all_ings: set[str]) -> list[str]:
    bad: list[str] = []
    if not text:
        return ["空摘要"]
    if len(text) > MAX_CHARS:
        bad.append(f"超长{len(text)}字")
    member_names = {names.get(m, m) for m in members}
    mentioned = [n for n in member_names if n and n in text]
    if len(mentioned) < 2:
        bad.append("菜名少于2个")
    # 非成员菜名：最长匹配掩码后逐个核对
    masked = text
    found: list[str] = []
    for nm in sorted(set(all_names.values()), key=len, reverse=True):
        if nm and nm in masked:
            found.append(nm)
            masked = masked.replace(nm, "□" * len(nm))
    for nm in found:
        if nm not in member_names:
            bad.append(f"出现非成员菜名:{nm}")
    # 非成员食材：只在「3 字以上、且不是菜名片段」的范围里查。
    # 2 字词（油/盐/水/糖/姜）到处都是，按它判违规等于把好摘要全打成 degraded；
    # 先掩掉菜名，「水煮鱼」里的「水」就不会被当成食材。
    for ing in sorted(all_ings, key=len, reverse=True):
        if len(ing) >= 3 and ing in masked and ing not in member_ings:
            bad.append(f"出现非成员食材:{ing}")
    if _NUM_UNIT.search(text):
        bad.append("出现数字用量")
    return bad


# ---------- 模板 ----------
def template_summary(members: list[str], recipes: dict[str, dict],
                     names: dict[str, str]) -> str:
    dish_names = [names.get(m, m) for m in members]
    common = _common_ingredients(members, recipes, top=4)
    parts = [f"本社区共{len(members)}道菜", f"代表菜有{'、'.join(dish_names[:6])}"]
    if common:
        parts.append(f"常用食材有{'、'.join(common)}")
    text = "；".join(parts) + "，做法可相互借鉴。"
    return text[:MAX_CHARS]


# ---------- LLM ----------
_PROMPT = """你是菜谱库的编辑。下面是一个菜品社区的信息，请写一段中文概览。
要求：
1. 不超过 120 字，一段话，不要分点、不要小标题；
2. 必须点名至少 2 道上面的成员菜；
3. 只能提上面出现过的菜名和食材，不要提别的菜、不要写任何用量数字；
4. 说清这个社区的共同点（口味、做法、场景），不要罗列全部菜名。
只输出 JSON：{"summary": "...", "key_dishes": ["..."], "key_ingredients": ["..."]}
"""


def _user_prompt(members: list[str], recipes: dict[str, dict], names: dict[str, str]) -> str:
    rep = _rep_dishes(members, recipes, 3)
    common = _common_ingredients(members, recipes, 6)
    dish_list = "、".join(names.get(m, m) for m in members[:24])
    return (f"成员菜（共{len(members)}道）：{dish_list}\n"
            f"常用食材：{'、'.join(common)}\n"
            f"代表菜：{'、'.join(names.get(d, d) for d in rep)}")


async def _llm_summary(members: list[str], recipes: dict[str, dict],
                       names: dict[str, str]) -> tuple[str, str]:
    from ..llm.client import get_llm
    raw = await get_llm().generate(_PROMPT, _user_prompt(members, recipes, names),
                                   fast=True, temperature=0.3)
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return "", ""
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "", ""
    return str(data.get("summary") or "").strip(), "llm"


# ---------- 主流程 ----------
def _cache_path(path: Path | None = None) -> Path:
    return path or (get_settings().processed_dir / "community_summaries.json")


def load_cache(path: Path | None = None) -> dict[str, dict]:
    """缓存键 = `层级:community_id`。L0 与 L1 会出现成员完全相同的组，
    只按 community_id 存会互相覆盖（第一版就这么丢了一半层级的摘要）。"""
    p = _cache_path(path)
    if not p.exists():
        return {}
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    out = {}
    for r in rows:
        if r.get("community_id"):
            out[f"{r.get('level', 'L0')}:{r['community_id']}"] = r
    return out


def save_cache(rows: list[dict], path: Path | None = None) -> Path:
    p = _cache_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


async def summarize_all(hierarchy: dict[str, list[list[str]]], *,
                        use_llm: bool = True,
                        levels: tuple[str, ...] = schema.SUMMARY_LLM_LEVELS,
                        path: Path | None = None) -> dict[str, list[dict]]:
    recipes = _load_recipes()
    names = _dish_names(recipes)
    all_names = names
    all_ings: set[str] = set()
    for did in names:
        all_ings.update(_ingredients(recipes, did))
    cache = load_cache(path)
    out: dict[str, list[dict]] = {}
    stats = {"llm_calls": 0, "cache_hits": 0, "degraded": 0, "violations": 0}

    for level in schema.LEVELS:
        groups = hierarchy.get(level) or []
        rows: list[dict] = []
        for members in groups:
            cid = community_id(members)
            member_ings: set[str] = set()
            for m in members:
                member_ings.update(_ingredients(recipes, m))
            cached = cache.get(f"{level}:{cid}")
            if cached and cached.get("prompt_version") == PROMPT_VERSION:
                stats["cache_hits"] += 1
                rows.append(cached)
                continue
            text = ""
            source = "template"
            bad: list[str] = []
            if use_llm and level in levels:
                for _attempt in range(2):
                    stats["llm_calls"] += 1
                    text, source = await _llm_summary(members, recipes, names)
                    bad = validate(text, members, names, member_ings, all_names, all_ings)
                    if text and not bad:
                        break
            if not text or bad:
                text = template_summary(members, recipes, names)
                source = "template"
                bad = validate(text, members, names, member_ings, all_names, all_ings)
                # 模板自己也可能写出非成员食材，这类只记录不改写
                if bad:
                    stats["violations"] += len([b for b in bad if "食材" not in b])
                # 只有「本该 LLM 生成却退成模板」才算降级；L0 设计上就用模板，不算
                degraded = level in levels
            else:
                degraded = False
            row = {
                "community_id": cid, "level": level, "summary": text,
                "source": source, "summary_degraded": degraded,
                "violations": bad, "n_members": len(members),
                "key_dishes": [names.get(d, d) for d in _rep_dishes(members, recipes, 3)],
                "evidence_ids": [d for d in _rep_dishes(members, recipes, 3)],
                "model": "llm-fast" if source == "llm" else "template",
                "prompt_version": PROMPT_VERSION,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if degraded:
                stats["degraded"] += 1
            rows.append(row)
        out[level] = rows
    save_cache([r for lv in out.values() for r in lv], path)
    out["_stats"] = [stats]  # type: ignore[assignment]
    return out


def summarize_community(members: list[str]) -> dict:
    """兼容旧调用：单社区模板摘要（同步、不调 LLM）。"""
    recipes = _load_recipes()
    names = _dish_names(recipes)
    text = template_summary(members, recipes, names)
    return {"community_id": community_id(members), "summary": text,
            "summary_degraded": False, "violations": [], "n_members": len(members),
            "avg_chars": len(text)}


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]