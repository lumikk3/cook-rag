"""Markdown -> Recipe 解析（规格书 3.2 / 3.3 / T2）。规则打底，LLM 只补规则抽不到的字段。"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..common.ids import to_dish_id, to_tip_id
from ..common.logging import get_logger
from ..common.models import Ingredient, Recipe, Step
from .enrich import derive_all, parse_total_time

log = get_logger("parser")

# 用料数量+单位：阿拉伯数字 + 中文/英文单位
_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(克|千克|kg|g|公斤|毫升|ml|斤|两|个|颗|根|条|片|块|勺|茶匙|汤匙|cm|厘米|度|分钟|分)")
_FUZZY_UNITS = {"适量", "少许", "若干", "少量", "一点"}


class ParseError(Exception):
    """解析失败，进 quarantine 而不是静默丢弃。"""


def _parse_title(text: str) -> tuple[str, str]:
    """取首个 # 标题；返回 (标题, 去掉标题行后的正文)。"""
    for line in text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            title = m.group(1).strip()
            rest = text[text.find(line) + len(line):]
            return title, rest
    raise ParseError("缺少 # 标题")


def _split_sections(text: str) -> tuple[str, list[dict]]:
    """按 ## 切分；返回 (前言, [{'title','body','subs':[{'title','body'}]}])。"""
    lines = text.splitlines()
    preamble: list[str] = []
    sections: list[dict] = []
    cur: dict | None = None
    sub: dict | None = None
    for line in lines:
        if line.startswith("## "):
            cur = {"title": line[3:].strip(), "body": [], "subs": []}
            sections.append(cur)
            sub = None
        elif line.startswith("### ") and cur is not None:
            sub = {"title": line[4:].strip(), "body": []}
            cur["subs"].append(sub)
        elif cur is not None:
            target = sub["body"] if sub is not None else cur["body"]
            target.append(line)
        else:
            preamble.append(line)
    return "\n".join(preamble), sections


def _find_section(sections: list[dict], keyword: str) -> dict | None:
    for s in sections:
        if keyword in s["title"]:
            return s
    return None


def _parse_difficulty(preamble: str) -> int | None:
    m = re.search(r"预估烹饪难度[：:]\s*([★☆]+)", preamble)
    if m:
        return m.group(1).count("★")
    return None


def _parse_time(preamble: str) -> int | None:
    """从前言抽总耗时（X 小时 / X 分钟）。

    语料里常见「备菜 7 分钟，烹饪 10 分钟，总共约 17 分钟」：旧实现取第一个
    「7 分钟」当总耗时，配餐/回答会把整道菜说成 7 分钟。明确写了总耗时或
    分段时间时先按总耗时/求和。
    """
    m = re.search(r"(?:总共|一共|合计|总计|全程|整体)[^\d]{0,4}"
                  r"(\d+(?:\.\d+)?)\s*小时", preamble)
    if m:
        return int(float(m.group(1)) * 60)
    m = re.search(r"(?:总共|一共|合计|总计|全程|整体)[^\d]{0,4}"
                  r"(\d+(?:\.\d+)?)\s*分钟", preamble)
    if m:
        return int(float(m.group(1)))
    parts = re.findall(r"(?:备菜|准备|烹饪|炒制|炖煮|蒸制|烤制|焖制)[^\d]{0,3}"
                       r"(\d+(?:\.\d+)?)\s*分钟", preamble)
    if len(parts) >= 2:
        return int(sum(float(p) for p in parts))
    m = re.search(r"(\d+(?:\.\d+)?)\s*小时", preamble)
    if m:
        return int(float(m.group(1)) * 60)
    m = re.search(r"(\d+)\s*分钟", preamble)
    if m:
        return int(m.group(1))
    return None


def _parse_servings(text: str) -> int | None:
    m = re.search(r"(\d+|[一二两三四五六七八九十])\s*(?:人份|人吃|位|个?人)", text)
    if not m:
        return None
    token = m.group(1)
    cn = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    return cn.get(token, int(token) if token.isdigit() else None)


def _name_from_line(line: str) -> str:
    """用料行的食材名：前导非分隔字符。"""
    s = line.lstrip("-* \t")
    m = re.match(r"^([^（(\s\d,，、]+)", s)
    return m.group(1).strip() if m else s.strip()


def _parse_amount_unit(line: str) -> tuple[float | None, str | None]:
    """抽 (amount, unit)；'适量/少许' 保留原文到 unit，amount=None。"""
    for kw in _FUZZY_UNITS:
        if kw in line:
            return None, kw
    m = _AMOUNT_RE.search(line)
    if m:
        return float(m.group(1)), m.group(2)
    return None, None


def _parse_ingredients(section: dict | None) -> list[Ingredient]:
    """解析 ## 计算 区，含 ### 子分组设置 group。"""
    out: list[Ingredient] = []
    if section is None:
        return out
    # 无子分组时整段都是主料；有子分组时分别归组，分组外的归主料
    def add_lines(lines: list[str], group: str) -> None:
        for line in lines:
            if not re.match(r"^\s*[-*]\s+", line):
                continue
            name = _name_from_line(line)
            if not name or len(name) > 20:
                continue
            amount, unit = _parse_amount_unit(line)
            out.append(Ingredient(name=name, amount=amount, unit=unit, group=group, raw=line.strip()))

    add_lines(section["body"], "主料")
    for sub in section["subs"]:
        group = sub["title"].strip() or "配料"
        add_lines(sub["body"], group)
    return out


_STEP_PREFIX_RE = re.compile(r"^\s*(\d+)\s*[.、]\s*(.+)$")


def _parse_steps(section: dict | None) -> list[Step]:
    """解析 ## 操作：编号列表为步骤，### 子标题并入 action。"""
    out: list[Step] = []
    if section is None:
        return out
    idx = 0
    # 先收集所有正文行（含子标题），子标题作为前缀
    flat: list[str] = []
    for line in section["body"]:
        flat.append(line)
    for sub in section["subs"]:
        flat.append(f"【{sub['title']}】")
        flat.extend(sub["body"])
    for line in flat:
        m = _STEP_PREFIX_RE.match(line)
        if m:
            idx += 1
            action = m.group(2).strip()
            dur = _parse_time(action)
            heat = _extract_heat(action)
            out.append(Step(index=idx, action=action, duration_minutes=dur, heat=heat))
    return out


_HEAT_WORDS = ["小火", "中火", "大火", "微火", "旺火"]


def _extract_heat(action: str) -> str | None:
    for w in _HEAT_WORDS:
        if w in action:
            return w
    return None


def _parse_tips(section: dict | None, extra: str) -> list[str]:
    tips: list[str] = []
    if section:
        for line in section["body"]:
            s = line.strip()
            if s.startswith(("-", "*")):
                tips.append(s.lstrip("-* "))
    return tips


def parse_recipe(rel_path: str, text: str, sha256: str = "") -> Recipe:
    """把一篇 Markdown 解析成 Recipe。tips 语料作为知识文档处理。"""
    is_tip = rel_path.startswith("tips/")
    title, rest = _parse_title(text)
    preamble, sections = _split_sections(rest)

    dish_id = to_tip_id(rel_path) if is_tip else to_dish_id(rel_path)
    display_name = Path(rel_path).stem
    name = re.sub(r"的做法$", "", title).strip() or display_name
    warnings: list[str] = []

    difficulty = _parse_difficulty(preamble)
    time_minutes = parse_total_time(preamble) or _parse_time(preamble)
    servings = _parse_servings(preamble)
    if time_minutes is None:
        warnings.append("time_minutes 未抽取到（前言无耗时描述）")
    if servings is None:
        warnings.append("servings 未抽取到")

    if is_tip:
        # 知识文档：无用料/步骤，全文进 intro
        return Recipe(
            dish_id=dish_id, name=name, display_name=display_name,
            category=["tips"], intro=(preamble + "\n" + rest).strip(),
            source_path=rel_path, parse_warnings=warnings, sha256=sha256,
        )

    category = [rel_path.split("/")[1]] if rel_path.startswith("dishes/") else []
    calc = _find_section(sections, "计算")
    ingredients = _parse_ingredients(calc)
    if not ingredients:
        warnings.append("ingredients 为空：## 计算 区未解析到用料")
    steps = _parse_steps(_find_section(sections, "操作"))
    tips = _parse_tips(_find_section(sections, "附加"), rest)
    tools = _extract_tools(_find_section(sections, "必备原料和工具"))
    derived = derive_all(name, preamble, text, tools, tips)
    time_minutes = time_minutes or derived["time_minutes"]
    servings = servings or derived["servings"]
    tools = derived["tools"]
    cuisine = derived["cuisine"]
    flavor = derived["flavor"]

    if not steps:
        warnings.append("steps 为空：## 操作 区未解析到编号步骤")
    # 致命错误：既没用料也没步骤 → quarantine
    if not ingredients and not steps:
        raise ParseError("无用料且无步骤")

    # 规则派生只采用原文显式表述；未命中的字段留空，不臆造。

    return Recipe(
        dish_id=dish_id, name=name, display_name=display_name, category=category,
        servings=servings, time_minutes=time_minutes, difficulty=difficulty,
        cuisine=cuisine, flavor=flavor, tools=tools,
        ingredients=ingredients, steps=steps, tips=tips,
        intro=preamble.strip(), source_path=rel_path,
        parse_warnings=warnings, sha256=sha256,
    )


_TOOL_NAMES = ["炒锅", "蒸锅", "空气炸锅", "电饭煲", "微波炉", "汤锅", "平底锅", "砂锅", "烤箱", "电饭煲", "高压锅", "不粘锅"]


def _extract_tools(section: dict | None) -> list[str]:
    if not section:
        return []
    text = "\n".join(section["body"])
    return [t for t in _TOOL_NAMES if t in text]


def run_check(raw_dir: Path, processed_dir: Path) -> int:
    """T2 验收 CLI：全量解析，输出总数/成功率/quarantine 分布，落 recipes.jsonl 与 quarantine.jsonl。"""
    from .manifest import load_manifest
    manifest = load_manifest(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    recipes_path = processed_dir / "recipes.jsonl"
    quar_path = processed_dir / "quarantine.jsonl"
    total = ok = 0
    reasons: Counter = Counter()
    seen_ids: set[str] = set()
    with recipes_path.open("w", encoding="utf-8") as rf, quar_path.open("w", encoding="utf-8") as qf:
        for entry in manifest["files"]:
            total += 1
            rel = entry["path"]
            try:
                # 路径穿越防护：manifest 相对路径必须解析后仍在 raw_dir 内
                # （含 `..`、绝对路径、指向外部的符号链接一律拒绝）。
                target = (raw_dir / rel).resolve()
                if not target.is_relative_to(raw_dir.resolve()):
                    raise ParseError(f"非法路径（越出 raw_dir）: {rel}")
                text = target.read_text(encoding="utf-8-sig")
                recipe = parse_recipe(rel, text, entry["sha256"])
                # 入库前断言 dish_id 唯一（规格 1.4）
                if recipe.dish_id in seen_ids:
                    raise ParseError(f"dish_id 重复: {recipe.dish_id}")
                seen_ids.add(recipe.dish_id)
                rf.write(recipe.model_dump_json() + "\n")
                ok += 1
            except ParseError as exc:
                # 业务性坏数据 → quarantine，继续处理其余文件
                reason = type(exc).__name__
                reasons[reason] += 1
                qf.write(json.dumps({"path": rel, "reason": f"{reason}: {exc}"}, ensure_ascii=False) + "\n")
            except Exception:
                # DECISION: 非 ParseError（IO/模型校验等程序 bug）不进 quarantine，
                # 否则构建期故障会被吞成「成功率下降」，掩盖真问题 → 记日志后向上抛。
                log.exception("parse_unexpected_error", path=rel)
                raise
    rate = ok / total if total else 0
    print(f"总数={total} 成功={ok} 成功率={rate:.2%} quarantine={total - ok}")
    print("quarantine 原因分布:", dict(reasons))
    return 0 if rate >= 0.95 else 1


if __name__ == "__main__":
    from ..settings import get_settings
    s = get_settings()
    mode = sys.argv[1] if len(sys.argv) > 1 else "--check"
    if mode == "--check":
        raise SystemExit(run_check(s.raw_dir, s.processed_dir))
