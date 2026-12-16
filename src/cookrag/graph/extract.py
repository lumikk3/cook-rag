"""三元组抽取 v2（方案 4.2）：7 类业务关系，每条边带 chunk_id 与 evidence。

与 v1 的差别：
- 关系类型改英文（决策 D1），JSONL 同时写 `rel_type` 与 `relation_zh`；
- 新增技法 / 口味 / 替代 / 别名四类边；
- `USES` 带 amount/unit/group/weight 属性，实体主键走 `norm`；
- 统一一套口径：`tips/*` 不建 Dish 节点（与 393→374 对齐）。

硬规则：缺 `chunk_id` 或 `evidence` 的边一律丢弃，`total / kept / dropped` 计数落日志与报告。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..common.logging import get_logger
from ..settings import get_settings
from . import schema
from .normalize import MergeLog, aliases_of, norm

log = get_logger("graph.extract")
EXTRACTOR_VERSION = "rule-v2"

# 内联替代：「生抽（替代：酱油 12 g + 盐 3 g）」
_INLINE_SUB = re.compile(r"[（(]\s*替代\s*[:：]\s*([^）)]+)[）)]")
# tips 里的替代句式。每条 pattern 用命名组 a=被替代、b=替代品，
# 最后一条是反序（「用 A 替代 B」里 B 才是被替代的）。顺序即优先级，命中一条就停。
_TIP_SUB_PATTERNS: tuple[re.Pattern, ...] = tuple(re.compile(p) for p in (
    r"(?P<a>[^\s，,。；;的]{2,8})(?:可以|可)用(?P<b>[^\s，,。；;的]{2,8})(?:来)?(?:代替|替代)",
    r"(?:没有|没了|用完|缺少)(?P<a>[^\s，,。；;的]{2,8})(?:的话)?(?:可以|可)?用"
    r"(?P<b>[^\s，,。；;的]{2,8})(?:来)?(?:代替|替代)",
    r"用(?P<b>[^\s，,。；;的]{2,8})(?:来)?(?:代替|替代)(?P<a>[^\s，,。；;的]{2,8})",
    r"把(?P<a>[^\s，,。；;的]{2,8})(?:换|替换|改)成(?P<b>[^\s，,。；;的]{2,8})",
    r"(?P<a>[^\s，,。；;的]{2,8})(?:替换|换)成(?P<b>[^\s，,。；;的]{2,8})",
))
_SPLIT_PLUS = re.compile(r"[+＋、]")
_AMOUNT = re.compile(r"([\d.]+)\s*(g|kg|ml|L|克|千克|毫升|升|勺|茶匙|汤匙|个|只|片)?")


def _load_recipes() -> list[dict]:
    path = get_settings().processed_dir / "recipes.jsonl"
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_chunks() -> dict[str, list[dict]]:
    path = get_settings().processed_dir / "chunks.jsonl"
    out: dict[str, list[dict]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(c.get("dish_id", ""), []).append(c)
    return out


def _pick_chunk(chunks: list[dict], kind: str) -> dict | None:
    for c in chunks:
        if c.get("kind") == kind:
            return c
    return chunks[0] if chunks else None


def _step_chunk_map(chunks: list[dict]) -> dict[int, str]:
    """步骤号 → chunk_id：step_block 的 meta.step_indices 覆盖了它包含的步骤。"""
    out: dict[int, str] = {}
    for c in chunks:
        if c.get("kind") != "step_block":
            continue
        meta = c.get("meta") or {}
        idx = meta.get("step_indices") or ([meta["step_index"]] if meta.get("step_index") else [])
        for i in idx:
            out.setdefault(int(i), c["chunk_id"])
    return out


def _known_ingredients(recipes: list[dict]) -> set[str]:
    return {norm(i.get("name") or "") for r in recipes for i in (r.get("ingredients") or [])} - {""}


def _dish_node(r: dict) -> dict:
    return {
        "dish_id": r["dish_id"],
        "name": r.get("name") or r.get("display_name"),
        "display_name": r.get("display_name") or r.get("name"),
        "category": list(r.get("category") or []),
        "is_dish": "tips" not in (r.get("category") or []),
        "time_minutes": r.get("time_minutes"),
        "difficulty": r.get("difficulty"),
        "servings": r.get("servings"),
        "source_path": r.get("source_path", ""),
        "sha256": r.get("sha256", ""),
    }


def _edge(*, rel: str, head: str, head_type: str, tail: str, tail_type: str,
          dish_id: str, chunk_id: str | None, evidence: str,
          props: dict | None = None) -> dict:
    return {
        "rel_type": rel,
        "relation_zh": schema.REL_ZH.get(rel, rel),
        "head": head, "head_type": head_type,
        "tail": tail, "tail_type": tail_type,
        "dish_id": dish_id,
        "chunk_id": chunk_id,
        "evidence": (evidence or "")[:200],
        "props": props or {},
        "extractor_version": EXTRACTOR_VERSION,
    }


def _extract_substitutes(r: dict, ings: list[dict], ing_chunk: dict | None,
                         tips_chunk: dict | None, known: set[str],
                         skipped: list[dict]) -> list[dict]:
    """替代边：内联「（替代：A 12g + B 3g）」优先，tips 句必须两个已知食材且方向可判。"""
    out: list[dict] = []
    chunk_id = ing_chunk["chunk_id"] if ing_chunk else None
    for ing in ings:
        raw = str(ing.get("raw") or "")
        m = _INLINE_SUB.search(raw)
        if not m or not chunk_id:
            continue
        target = norm(ing.get("name") or "")
        if not target:
            continue
        for part in _SPLIT_PLUS.split(m.group(1)):
            part = part.strip()
            if not part:
                continue
            am = _AMOUNT.search(part)
            name = _AMOUNT.sub("", part).strip()
            src = norm(name)
            if not src or src == target:
                continue
            out.append(_edge(
                rel=schema.SUBSTITUTE_OF, head=src, head_type=schema.INGREDIENT,
                tail=target, tail_type=schema.INGREDIENT, dish_id=r["dish_id"],
                chunk_id=chunk_id, evidence=raw,
                props={"amount": am.group(1) if am else None,
                       "unit": (am.group(2) if am else None),
                       "source": "corpus", "note": "内联替代"},
            ))
    if not tips_chunk:
        return out
    for tip in (r.get("tips") or []):
        hit = None
        for pat in _TIP_SUB_PATTERNS:
            hit = pat.search(str(tip))
            if hit:
                break
        if hit is None:
            continue
        a_raw, b_raw = hit.group("a"), hit.group("b")
        a, b = _known_in(a_raw, known), _known_in(b_raw, known)
        # 两个都必须是已知食材，否则很可能把「用中小火代替大火」这类当替代
        if not a or not b or a == b:
            skipped.append({"dish_id": r["dish_id"], "reason": "方向不明或非食材",
                            "text": str(tip)[:80], "a": a_raw, "b": b_raw})
            continue
        out.append(_edge(
            rel=schema.SUBSTITUTE_OF, head=b, head_type=schema.INGREDIENT,
            tail=a, tail_type=schema.INGREDIENT, dish_id=r["dish_id"],
            chunk_id=tips_chunk["chunk_id"], evidence=str(tip),
            props={"ratio": None, "note": hit.group(0)[:60], "source": "corpus"},
        ))
    return out


def _known_in(raw: str, known: set[str]) -> str | None:
    """从正则抓到的一小段里挑出真正的食材名。

    句式匹配常把修饰语一起抓进来（「腌制的时候姜片可用料酒代替」里 a=时候姜片），
    这里按「最长的已知食材后缀」还原，抓不到就返回 None（宁可不建边，也不猜）。
    """
    if not raw:
        return None
    n = norm(raw)
    if n in known:
        return n
    for take in range(len(raw) - 1, 1, -1):
        cand = norm(raw[-take:])
        if cand in known:
            return cand
    return None


def _alias_edges(recipes: list[dict], chunks: dict[str, list[dict]]) -> list[dict]:
    """别名边：同 display_name 的多个 dish_id，取 source 顺序第一个为 canonical。"""
    by_name: dict[str, list[dict]] = {}
    for r in recipes:
        if r["dish_id"].startswith("tips/"):
            continue
        name_key = r.get("display_name") or r.get("name") or ""
        if name_key:
            by_name.setdefault(name_key, []).append(r)
    out: list[dict] = []
    for _name, group in by_name.items():
        if len(group) < 2:
            continue
        group = sorted(group, key=lambda x: x.get("source_path", ""))
        canonical = group[0]
        for other in group[1:]:
            # DECISION: 旧写法 `_pick_chunk(...) or {} and (...).get("chunk_id")`
            # 因 `and` 优先级高于 `or` 恒等于 chunk dict 或 {}，永不是字符串。
            pc = _pick_chunk(chunks.get(other["dish_id"], []), "dish_card")
            out.append(_edge(
                rel=schema.ALIAS_OF, head=other["dish_id"], head_type=schema.DISH,
                tail=canonical["dish_id"], tail_type=schema.DISH, dish_id=other["dish_id"],
                chunk_id=(pc or {}).get("chunk_id"),
                evidence=f"{other.get('source_path','')} ↔ {canonical.get('source_path','')}",
            ))
    return out


def extract_all() -> list[dict]:
    """返回全部边（不写盘）。计数与丢弃原因在日志里。"""
    recipes = _load_recipes()
    chunks = _load_chunks()
    known = _known_ingredients(recipes)
    merges = MergeLog()
    triples: list[dict] = []
    skipped: list[dict] = []
    seen_uses: dict[tuple[str, str], dict] = {}

    for r in recipes:
        did = r["dish_id"]
        if did.startswith("tips/"):
            continue  # tips 语料是知识文档，不进菜谱图谱
        ch = chunks.get(did, [])
        ing_chunk = _pick_chunk(ch, "ingredient_block")
        card_chunk = _pick_chunk(ch, "dish_card") or ing_chunk
        tips_chunk = _pick_chunk(ch, "tips_block")
        step_map = _step_chunk_map(ch)
        ings = r.get("ingredients") or []

        for ing in ings:
            raw_name = str(ing.get("name") or "").strip()
            n = norm(raw_name)
            if not n:
                continue
            merges.add(raw_name, n)
            # 同一道菜里同一种食材可能写两次（主料一次、调料一次），图里只留一条边，
            # 否则 MERGE 会把它合并成一条，库内计数和文件计数对不上（实测 USES 差 31 条）。
            key = (did, n)
            if key in seen_uses:
                edge = seen_uses[key]
                edge["props"]["weight"] = float(edge["props"].get("weight") or 1.0) + 1.0
                g = edge["props"].get("groups") or [edge["props"].get("group")]
                if ing.get("group") and ing.get("group") not in g:
                    g.append(ing.get("group"))
                edge["props"]["groups"] = g
                continue
            edge = _edge(
                rel=schema.USES, head=did, head_type=schema.DISH,
                tail=n, tail_type=schema.INGREDIENT, dish_id=did,
                chunk_id=ing_chunk["chunk_id"] if ing_chunk else None,
                evidence=str(ing.get("raw") or f"{raw_name} {ing.get('amount') or ''}").strip(),
                props={"name": raw_name, "aliases": aliases_of(n),
                       "amount": ing.get("amount"), "unit": ing.get("unit"),
                       "group": ing.get("group", "主料"), "weight": 1.0},
            )
            seen_uses[key] = edge
            triples.append(edge)

        seen_tools: set[str] = set()
        for tool in r.get("tools") or []:
            t_name = str(tool).strip()
            if not t_name or t_name in seen_tools:
                continue
            seen_tools.add(t_name)
            triples.append(_edge(
                rel=schema.NEEDS_TOOL, head=did, head_type=schema.DISH,
                tail=t_name, tail_type=schema.TOOL, dish_id=did,
                chunk_id=card_chunk["chunk_id"] if card_chunk else None,
                evidence=t_name,
            ))

        for cat in r.get("category") or []:
            triples.append(_edge(
                rel=schema.BELONGS_TO, head=did, head_type=schema.DISH,
                tail=str(cat), tail_type=schema.CATEGORY, dish_id=did,
                chunk_id=card_chunk["chunk_id"] if card_chunk else None,
                evidence=r.get("display_name") or did,
            ))

        # 技法：每个菜每技法只建一条，evidence 取第一次提到它的步骤原文
        seen_tech: dict[str, tuple[int, str]] = {}
        for st in r.get("steps") or []:
            action = str(st.get("action") or "")
            idx = int(st.get("index") or 0)
            for tech in schema.TECHNIQUES:
                if tech in action and tech not in seen_tech:
                    seen_tech[tech] = (idx, action)
        for tech, (idx, action) in seen_tech.items():
            triples.append(_edge(
                rel=schema.USES_TECHNIQUE, head=did, head_type=schema.DISH,
                tail=tech, tail_type=schema.TECHNIQUE, dish_id=did,
                chunk_id=step_map.get(idx) or (ing_chunk["chunk_id"] if ing_chunk else None),
                evidence=action,
                props={"step_index": idx},
            ))

        # 口味：intro / tips / 步骤里命中词表，evidence 取命中句（截 120 字）
        flavor_hits: dict[str, str] = {}
        for text in [r.get("intro") or ""] + list(r.get("tips") or []) + \
                [str(s.get("action") or "") for s in (r.get("steps") or [])]:
            if not text:
                continue
            for word, flav in schema.FLAVOR_WORDS.items():
                if word in text and flav not in flavor_hits:
                    # 取命中句
                    for sent in re.split(r"[。；;\n]", text):
                        if word in sent:
                            flavor_hits[flav] = sent.strip()[:120]
                            break
        for flav, ev in flavor_hits.items():
            triples.append(_edge(
                rel=schema.HAS_FLAVOR, head=did, head_type=schema.DISH,
                tail=flav, tail_type=schema.FLAVOR, dish_id=did,
                chunk_id=card_chunk["chunk_id"] if card_chunk else None,
                evidence=ev,
            ))

        triples.extend(_extract_substitutes(r, ings, ing_chunk, tips_chunk, known, skipped))

    triples.extend(_alias_edges(recipes, chunks))

    kept = [t for t in triples if t["chunk_id"] and t["evidence"]]
    merges.flush()
    log.info("graph_extract_v2", total=len(triples), kept=len(kept),
             dropped=len(triples) - len(kept), substitutes=len(skipped))
    if skipped:
        p = get_settings().processed_dir / "substitute_skipped.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in skipped:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept


def extract_dishes() -> list[dict]:
    return [_dish_node(r) for r in _load_recipes() if not r["dish_id"].startswith("tips/")]


def write_triples(triples: list[dict], path: Path | None = None) -> Path:
    s = get_settings()
    out = path or (s.processed_dir / "triples.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for t in triples:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return out


def main() -> int:
    triples = extract_all()
    p = write_triples(triples)
    by_rel: dict[str, int] = {}
    for t in triples:
        by_rel[t["rel_type"]] = by_rel.get(t["rel_type"], 0) + 1
    print(f"wrote {len(triples)} triples to {p}")
    print(json.dumps(by_rel, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
