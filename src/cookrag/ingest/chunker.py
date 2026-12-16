"""切块（规格书 3.4）：把 Recipe 切成 dish_card / ingredient_block / step_block /
tips_block / knowledge_block 五类块，chunk_id 确定性，父路径保留。"""
from __future__ import annotations

from ..common.ids import deterministic_id
from ..common.logging import get_logger
from ..common.models import Chunk, Recipe

log = get_logger("chunker")

MAX_BLOCK_CHARS = 1200  # ~500 tokens 的保守字符上限
STEPS_PER_BLOCK = 2  # DECISION: 相邻 2 步合并为一块，使总块数落在 [2500,4500] 且粒度适中


def _cid(dish_id: str, kind: str, idx: int) -> str:
    return deterministic_id(dish_id, kind, str(idx))


def _dish_card(r: Recipe) -> Chunk:
    parts = [r.display_name]
    if r.category:
        parts.append("分类:" + "/".join(r.category))
    if r.difficulty:
        parts.append(f"难度:{'★' * r.difficulty}")
    if r.time_minutes:
        parts.append(f"耗时:{r.time_minutes}分钟")
    if r.intro:
        parts.append(r.intro[:200])
    text = "；".join(parts)
    return Chunk(
        chunk_id=_cid(r.dish_id, "dish_card", 0),
        dish_id=r.dish_id,
        kind="dish_card",
        text=text,
        parent_path=r.category + [r.display_name],
        meta={"name": r.name, "difficulty": r.difficulty, "time_minutes": r.time_minutes},
    )


def _ingredient_blocks(r: Recipe) -> list[Chunk]:
    """按 group 分组的用料块。"""
    groups: dict[str, list[str]] = {}
    for ing in r.ingredients:
        amt = ing.unit if ing.amount is None else f"{ing.amount:g} {ing.unit or ''}".strip()
        groups.setdefault(ing.group, []).append(f"{ing.name} {amt}".strip())
    out: list[Chunk] = []
    for i, (group, items) in enumerate(groups.items()):
        text = f"{r.display_name}·{group}：" + "；".join(items)
        out.append(Chunk(
            chunk_id=_cid(r.dish_id, "ingredient_block", i),
            dish_id=r.dish_id, kind="ingredient_block", text=text,
            parent_path=r.category + [r.display_name, group],
            meta={"group": group},
        ))
    return out


def _step_blocks(r: Recipe) -> list[Chunk]:
    out: list[Chunk] = []
    steps = r.steps
    for bi in range(0, len(steps), STEPS_PER_BLOCK):
        grp = steps[bi:bi + STEPS_PER_BLOCK]
        text = "；".join(f"{r.display_name} 步骤{s.index}：{s.action}" for s in grp)
        out.append(Chunk(
            chunk_id=_cid(r.dish_id, "step_block", bi // STEPS_PER_BLOCK),
            dish_id=r.dish_id, kind="step_block", text=text,
            parent_path=r.category + [r.display_name, f"步骤{grp[0].index}"],
            meta={"step_index": grp[0].index,
                  "step_indices": [s.index for s in grp],
                  "heat": grp[0].heat,
                  "duration_minutes": grp[0].duration_minutes},
        ))
    return out


def _tips_block(r: Recipe) -> Chunk | None:
    if not r.tips:
        return None
    text = f"{r.display_name} 小贴士：" + "；".join(r.tips)
    return Chunk(
        chunk_id=_cid(r.dish_id, "tips_block", 0),
        dish_id=r.dish_id, kind="tips_block", text=text,
        parent_path=r.category + [r.display_name, "小贴士"],
    )


def _knowledge_blocks(r: Recipe) -> list[Chunk]:
    """tips 知识文档：按 ## 二级标题切分。"""
    text = r.intro or r.name
    parts: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if buf:
                parts.append("\n".join(buf))
            buf = [line]
        else:
            buf.append(line)
    if buf:
        parts.append("\n".join(buf))
    parts = parts or [text]
    out: list[Chunk] = []
    for i, p in enumerate(parts):
        if len(p) > MAX_BLOCK_CHARS:
            # 静默截断会丢正文且无人察觉 → 至少留下可检索的日志
            log.warning("knowledge_block_truncated", index=i, chars=len(p),
                        limit=MAX_BLOCK_CHARS, dish_id=r.dish_id)
        out.append(Chunk(
            chunk_id=_cid(r.dish_id, "knowledge_block", i),
            dish_id=r.dish_id, kind="knowledge_block", text=p[:MAX_BLOCK_CHARS],
            parent_path=["tips", r.display_name],
        ))
    return out


def chunk_recipe(recipe: Recipe) -> list[Chunk]:
    if recipe.dish_id.startswith("tips/"):
        return _knowledge_blocks(recipe)
    chunks = [_dish_card(recipe), *_ingredient_blocks(recipe), *_step_blocks(recipe)]
    tips = _tips_block(recipe)
    if tips:
        chunks.append(tips)
    # 超长块拆半（保证检索粒度），确定性后缀
    final: list[Chunk] = []
    for c in chunks:
        if len(c.text) <= MAX_BLOCK_CHARS:
            final.append(c)
        else:
            half = len(c.text) // 2
            # DECISION: 奇数长度时旧写法 c.text[j*half:(j+1)*half] 的第二半会丢掉末字符；
            # 改成 s[:half] + s[half:]，两半合起来恰好覆盖原文。
            segs = (c.text[:half], c.text[half:])
            for j, seg in enumerate(segs):
                final.append(c.model_copy(update={
                    "chunk_id": c.chunk_id + f"_p{j}", "text": seg,
                }))
    return final
