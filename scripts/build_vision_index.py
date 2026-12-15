"""建图片索引（方案 6.2/6.3）：扫 HowToCook 图片 → images.jsonl → Milvus + ES。

用法：
    python scripts/build_vision_index.py --scan          # 只扫描生成 images.jsonl
    python scripts/build_vision_index.py --captions      # 补 VLM 描述（花钱，落盘缓存）
    python scripts/build_vision_index.py --index         # 写 Milvus + ES
    python scripts/build_vision_index.py --all           # scan + captions + index
    python scripts/build_vision_index.py --rebuild       # 删集合重建
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.common.logging import configure_logging, get_logger  # noqa: E402
from cookrag.settings import REPO_ROOT, get_settings  # noqa: E402

log = get_logger("build_vision_index")

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MIN_EDGE = 300


def _corpus_root() -> Path:
    raw = get_settings().corpus_local_path
    p = Path(raw) if raw else Path("E:/项目二/HowToCook")
    return p if p.is_absolute() else REPO_ROOT / p


def _dish_id_from_path(rel: Path) -> str:
    """dishes/<类别>/<菜名>[/<菜名>]/x.jpg → <类别>/<菜名>（与三库 dish_id 对齐）。"""
    parts = rel.parts
    if parts and parts[0] == "dishes":
        parts = parts[1:]
    if len(parts) >= 3 and parts[1] == parts[2]:
        return f"{parts[0]}/{parts[1]}"
    return "/".join(parts[:2])


def scan() -> list[dict]:
    root = _corpus_root() / "dishes"
    if not root.is_dir():
        raise SystemExit(f"语料目录不存在：{root}")
    from PIL import Image

    overrides = {}
    ov_path = REPO_ROOT / str(get_settings().vision_cfg.get("vision", {})
                              .get("overrides_json", "data/processed/image_overrides.json"))
    if ov_path.is_file():
        overrides = json.loads(ov_path.read_text(encoding="utf-8"))

    rows: list[dict] = []
    seen_sha: set[str] = set()
    dropped = {"small": 0, "corrupt": 0, "dup": 0}
    by_dish: dict[str, int] = {}

    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        rel = p.relative_to(_corpus_root())
        dish_id = _dish_id_from_path(rel)
        try:
            raw = p.read_bytes()
            sha = hashlib.sha1(raw).hexdigest()
            if sha in seen_sha:
                dropped["dup"] += 1
                continue
            with Image.open(p) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            dropped["corrupt"] += 1
            continue
        if min(w, h) < MIN_EDGE:
            dropped["small"] += 1
            continue
        seen_sha.add(sha)
        idx = by_dish.get(dish_id, 0)
        by_dish[dish_id] = idx + 1
        kind = overrides.get(str(rel)) or ("finished" if idx == 0 else "step")
        rows.append({"image_id": f"img_{sha[:12]}", "dish_id": dish_id,
                     "rel_path": str(rel).replace("\\", "/"), "kind": kind,
                     "width": w, "height": h, "bytes": len(raw), "sha256": sha,
                     "quality": "ok"})

    out = REPO_ROOT / "data/processed/images.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    log.info("images_scanned", total=len(rows), dishes=len(by_dish), **dropped)
    print(f"图片 {len(rows)} 张，覆盖 {len(by_dish)} 道菜；丢弃 {dropped}")
    return rows


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def build_captions(rows: list[dict]) -> None:
    from cookrag.vision.caption import caption_paths

    cap_path = REPO_ROOT / "data/processed/image_captions.jsonl"
    cache: dict[str, dict] = {}
    for r in _load_jsonl(cap_path):
        cache[str(REPO_ROOT / r["rel_path"])] = r
    todo = [_corpus_root() / r["rel_path"] for r in rows
            if str(REPO_ROOT / r["rel_path"]) not in cache]
    print(f"需要生成描述 {len(todo)} 张（已有 {len(cache)} 张）")
    done = await caption_paths(todo, cache)
    lines = []
    for r in rows:
        key = str(_corpus_root() / r["rel_path"])
        got = done.get(key)
        if not got:
            continue
        lines.append(json.dumps({"image_id": r["image_id"], "dish_guess": got.get("dish_guess", ""),
                                 "visible_ingredients": got.get("visible_ingredients", []),
                                 "cooking_clues": got.get("cooking_clues", []),
                                 "caption": got.get("caption", ""),
                                 "model": got.get("model", "fast"),
                                 "prompt_version": got.get("prompt_version", "cap-v1"),
                                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                ensure_ascii=False))
    cap_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"描述落盘 {len(lines)} 条 → {cap_path}")


def _captions_map() -> dict[str, str]:
    out: dict[str, str] = {}
    cap_path = REPO_ROOT / "data/processed/image_captions.jsonl"
    if cap_path.is_file():
        for r in _load_jsonl(cap_path):
            if r.get("caption"):
                out[r["image_id"]] = r["caption"]
    return out


def _cheap_captions(rows: list[dict]) -> dict[str, str]:
    """零成本描述：用菜名 + 主要食材 + 菜谱首句拼。

    「文字找图」（如「番茄炒蛋的照片」）靠这几样就够；VLM 的观感描述
    （颜色/汤汁）要花钱，用 --captions 显式触发。
    """
    import json as _json

    recipes: dict[str, dict] = {}
    rp = REPO_ROOT / "data/processed/recipes.jsonl"
    if rp.is_file():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = _json.loads(line)
            recipes[r["dish_id"]] = r
    out: dict[str, str] = {}
    for r in rows:
        rec = recipes.get(r["dish_id"]) or {}
        name = rec.get("display_name") or r["dish_id"].split("/")[-1]
        ings = [i.get("name") for i in (rec.get("ingredients") or []) if i.get("name")][:8]
        intro = (rec.get("intro") or rec.get("description") or "").strip()[:60]
        parts = [f"{name} 成品图" if r["kind"] == "finished" else f"{name} 步骤图", name]
        if ings:
            parts.append("食材：" + "、".join(ings))
        if intro:
            parts.append(intro)
        out[r["image_id"]] = "，".join(parts)[:200]
    return out


def build_index(rows: list[dict], rebuild: bool = False) -> None:
    from cookrag.vision.encoder import get_encoder
    from cookrag.vision.indexer import ImageKeywordStore, ImageVectorStore

    enc = get_encoder()
    if not enc.available:
        raise SystemExit("CLIP 权重缺失：先跑 scripts/download_models.py --repo "
                         "OFA-Sys/chinese-clip-vit-base-patch16")

    vec = ImageVectorStore()
    kw = ImageKeywordStore()
    if rebuild:
        vec.drop()
        vec.close()
        vec = ImageVectorStore()

    caps = _captions_map()
    cheap = _cheap_captions(rows)
    for k, v in cheap.items():
        caps.setdefault(k, v)
    corpus = _corpus_root()
    t0 = time.perf_counter()
    batch: list[dict] = []
    for i, r in enumerate(rows, 1):
        path = corpus / r["rel_path"]
        try:
            emb = enc.encode_image(str(path))
        except Exception as exc:  # noqa: BLE001
            log.warning("encode_failed", image=r["image_id"], error=str(exc)[:80])
            continue
        batch.append({"image_id": r["image_id"], "dish_id": r["dish_id"], "kind": r["kind"],
                      "path": r["rel_path"], "caption": caps.get(r["image_id"], ""),
                      "embedding": emb})
        if len(batch) >= 32:
            vec.upsert(batch)
            kw.upsert(batch)
            batch = []
            print(f"  已索引 {i}/{len(rows)}")
    if batch:
        vec.upsert(batch)
        kw.upsert(batch)
    kw.refresh()
    dt = time.perf_counter() - t0

    report = {"ts": time.strftime("%Y-%m-%d_%H%M%S"), "images": len(rows),
              "milvus_count": vec.count(), "es_count": kw.count(),
              "elapsed_s": round(dt, 1), "dim": 512,
              "covered_dishes": len({r["dish_id"] for r in rows})}
    out = REPO_ROOT / f"reports/vision_build_{report['ts']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    vec.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--captions", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    configure_logging("INFO")

    do_scan = args.scan or args.all
    do_caps = args.captions or args.all
    do_index = args.index or args.all or args.rebuild
    if not (do_scan or do_caps or do_index):
        ap.print_help()
        return

    rows = _load_jsonl(REPO_ROOT / "data/processed/images.jsonl")
    if (do_scan or not rows) and (do_scan or do_index or do_caps):
        rows = scan()
    if do_caps:
        asyncio.run(build_captions(rows))
    if do_index:
        build_index(rows, rebuild=args.rebuild)


if __name__ == "__main__":
    main()