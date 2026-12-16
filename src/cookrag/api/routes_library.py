"""知识库目录（前端「菜谱库目录」页）：全量条目索引 + 原始 Markdown 原文。

DECISION: 目录读 `recipes.jsonl`（结构化索引），正文直接读语料里的 `.md` 原件，
不做二次改写——用户点开看到的必须就是知识库里那份内容文件，而不是模型复述。
语料根按 `CORPUS_LOCAL_PATH` 优先、`data/raw` 兜底（fetch 时按同样相对路径镜像过）。
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from ..common.errors import CookRagError
from ..common.logging import get_logger, get_trace_id
from ..common.models import Envelope
from ..settings import get_settings
from ..tools.recipe import _load_recipes

router = APIRouter()
log = get_logger("api.library")

# 目录顺序按家常做菜时的使用频次排，tips 放最后单列
CATEGORY_ORDER = [
    "meat_dish", "vegetable_dish", "staple", "aquatic", "soup",
    "breakfast", "drink", "dessert", "condiment", "semi-finished", "tips",
]
CATEGORY_LABEL = {
    "meat_dish": "荤菜",
    "vegetable_dish": "素菜",
    "staple": "主食",
    "aquatic": "水产",
    "soup": "汤羹",
    "breakfast": "早餐",
    "drink": "饮品",
    "dessert": "甜点",
    "condiment": "调料",
    "semi-finished": "半成品",
    "tips": "厨房技巧",
}
# tips 下的子目录：advanced=进阶技巧，learn=厨具与基础
TIPS_SUB_LABEL = {"advanced": "进阶技巧", "learn": "厨具与常识"}


def _corpus_roots() -> list[Path]:
    roots: list[Path] = []
    corpus = (get_settings().corpus_local_path or "").strip()
    if corpus:
        roots.append(Path(corpus))
    roots.append(get_settings().raw_dir)
    return roots


def _read_doc(rel_path: str) -> tuple[str | None, str | None]:
    """按相对路径读原件；返回 (正文, 实际命中路径)。做了目录穿越防护。"""
    if not rel_path or rel_path.startswith(("/", "\\")) or ".." in rel_path:
        return None, None
    # Windows 下 `C:\x` 这类绝对路径不以分隔符开头，得单独拦
    if Path(rel_path).is_absolute() or re.match(r"^[A-Za-z]:", rel_path):
        return None, None
    for root in _corpus_roots():
        try:
            root_abs = root.resolve()
            target = (root_abs / rel_path.replace("\\", "/")).resolve()
            if root_abs not in target.parents:  # 越界（软链接/..）直接放弃
                continue
            if target.is_file():
                return target.read_text(encoding="utf-8", errors="replace"), str(target)
        except OSError as exc:  # 盘符不存在 / 权限不足等，换下一个根
            log.warning("library_read_root_failed", root=str(root), error=str(exc)[:80])
    return None, None


# 配图只放行位图后缀，避免把 .md / .git 之类的东西当资源读出去
_IMAGE_MEDIA = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _resolve_asset(rel_path: str) -> Path | None:
    """把 Markdown 里 `./xxx.jpg` 这类相对路径解析成语料内的真实图片文件。

    与 `_read_doc` 同一套穿越防护：拒绝绝对路径、`..`、非图片后缀，且必须落在语料根内。
    """
    if not rel_path or rel_path.startswith(("/", "\\")) or ".." in rel_path:
        return None
    if Path(rel_path).is_absolute() or re.match(r"^[A-Za-z]:", rel_path):
        return None
    if Path(rel_path).suffix.lower() not in _IMAGE_MEDIA:
        return None
    for root in _corpus_roots():
        try:
            root_abs = root.resolve()
            target = (root_abs / rel_path.replace("\\", "/")).resolve()
            if root_abs not in target.parents:  # 越界（软链接/..）直接放弃
                continue
            if target.is_file():
                return target
        except OSError as exc:
            log.warning("library_asset_root_failed", root=str(root), error=str(exc)[:80])
    return None


@router.get("/library/image")
async def library_image(path: str = Query(min_length=1, max_length=512)):
    """菜谱配图：把 Markdown 里的 `![成品](./微波炉鸡蛋羹.jpg)` 变成可渲染的图片。

    只读、只放行位图；语料文件很少变，给一周的强缓存 + ETag。
    """
    target = _resolve_asset(path)
    if target is None:
        raise CookRagError(message=f"image not found: {path}", code="E_NOT_FOUND",
                           http_status=404,
                           user_message="这张配图不在语料目录里，可能已随语料更新被移除")
    stat = target.stat()
    return FileResponse(
        target,
        media_type=_IMAGE_MEDIA[target.suffix.lower()],
        headers={
            "Cache-Control": "public, max-age=604800",
            "ETag": f'"{int(stat.st_mtime)}-{stat.st_size}"',
        },
    )


def _clean_intro(text: str, limit: int = 64) -> str:
    """卡片上的一行简介：去掉代码块、列表符号和多余空白，只留头一句人话。"""
    if not text:
        return ""
    # 代码围栏整段丢弃（tips 里常是厨房清单）
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
    # 图片语法整体丢掉（intro 里常混着 `![成品](xxx.jpg)`），链接只留文字
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*_>#|]+", "", text)
    text = re.sub(r"^\s*[-+]\s+", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text).strip()
    cut = re.split(r"[。！？；]", text, maxsplit=1)[0]
    return (cut or text)[:limit]


def _item(r: dict) -> dict:
    tips_sub = ""
    if r.get("category") and r["category"][0] == "tips":
        parts = r.get("dish_id", "").split("/")
        tips_sub = parts[1] if len(parts) > 2 else ""
    return {
        "dish_id": r["dish_id"],
        "name": r.get("display_name") or r.get("name") or r["dish_id"],
        "category": (r.get("category") or ["other"])[0],
        "tips_sub": tips_sub or None,
        "time_minutes": r.get("time_minutes"),
        "difficulty": r.get("difficulty"),
        "intro": _clean_intro(r.get("intro") or ""),
        "kind": "tips" if tips_sub or (r.get("category") or [""])[0] == "tips" else "dish",
    }


@router.get("/library")
async def library_index():
    """目录索引：按类目分组，每个类目内按菜名排序。"""
    recipes = _load_recipes()
    buckets: dict[str, list[dict]] = {}
    for r in recipes.values():
        cat = (r.get("category") or ["other"])[0]
        buckets.setdefault(cat, []).append(_item(r))

    ordered = [c for c in CATEGORY_ORDER if c in buckets]
    ordered += [c for c in buckets if c not in CATEGORY_ORDER]

    groups = []
    for cat in ordered:
        items = sorted(buckets[cat], key=lambda x: x["name"])
        groups.append({
            "key": cat,
            "label": CATEGORY_LABEL.get(cat, cat),
            "count": len(items),
            "items": items,
        })

    dish_count = sum(1 for g in groups if g["key"] != "tips" for _ in g["items"])
    tips_count = len(buckets.get("tips", []))
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        "total": len(recipes),
        "dish_count": dish_count,
        "tips_count": tips_count,
        "category_labels": CATEGORY_LABEL,
        "tips_sub_labels": TIPS_SUB_LABEL,
        "groups": groups,
    })


@router.get("/library/doc/{dish_id:path}")
async def library_doc(dish_id: str):
    """单条知识库内容的原文：Markdown 正文 + 出处与结构化元信息。"""
    recipes = _load_recipes()
    r = recipes.get(dish_id)
    if not r:
        raise CookRagError(message=f"知识库里没有 dish_id={dish_id}", code="E_NOT_FOUND",
                           http_status=404, user_message="知识库里没有这一条，可能已被移除")

    rel = r.get("source_path") or ""
    markdown, _resolved = _read_doc(rel)
    item = _item(r)
    return Envelope(ok=True, trace_id=get_trace_id(), data={
        **item,
        "source_path": rel,
        # DECISION: 原先返回 resolved_path（语料根绝对路径，含主机目录结构），属内部
        # 信息泄露；正文与相对出处已够前端用，绝对路径只留在服务端日志里。
        "markdown": markdown,
        "exists": markdown is not None,
        "chars": len(markdown or ""),
        "meta": {
            "servings": r.get("servings"),
            "time_minutes": r.get("time_minutes"),
            "difficulty": r.get("difficulty"),
            "ingredient_count": len(r.get("ingredients") or []),
            "step_count": len(r.get("steps") or []),
            "sha256": r.get("sha256") or "",
        },
    })
