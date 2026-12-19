"""语料 manifest（规格书 3.1 / T1）：拉取后留痕，路径 + sha256 + size，可追溯。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

EXCLUDE_RULES = [
    ("template", "模板目录，非真实菜谱"),
    ("示例", "示例菜，非真实菜谱"),
    ("example", "示例菜，非真实菜谱"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def exclude_reason(rel_path: str) -> str | None:
    """命中黑名单返回剔除原因，否则 None。原因写进 manifest 而不是静默丢弃。"""
    low = rel_path.lower()
    for key, reason in EXCLUDE_RULES:
        if key in low or key in rel_path:
            return reason
    return None


def list_markdown(source_root: Path) -> list[tuple[str, Path]]:
    """枚举 dishes/ 与 tips/ 下全部 .md，返回 (相对源根的 posix 路径, 绝对路径)。"""
    found: list[tuple[str, Path]] = []
    for sub in ("dishes", "tips"):
        base = source_root / sub
        if not base.exists():
            continue
        for md in sorted(base.rglob("*.md")):
            rel = md.relative_to(source_root).as_posix()
            found.append((rel, md))
    return found


def build_manifest(raw_dir: Path, source_commit: str = "") -> dict[str, Any]:
    """扫描 data/raw 生成 manifest：files/excluded + 可追溯的内容摘要。"""
    files: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for rel, abspath in list_markdown(raw_dir):
        reason = exclude_reason(rel)
        if reason:
            excluded.append({"path": rel, "reason": reason})
            continue
        files.append({
            "path": rel,
            "sha256": sha256_file(abspath),
            "size": abspath.stat().st_size,
        })
    digest = hashlib.sha256()
    for row in files:
        digest.update(f"{row['path']}:{row['sha256']}\n".encode())
    return {
        "source_commit": source_commit,
        "corpus_digest": digest.hexdigest(),
        "files": files,
        "excluded": excluded,
    }


def write_manifest(raw_dir: Path, manifest: dict[str, Any]) -> Path:
    out = raw_dir / "manifest.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return out


def load_manifest(raw_dir: Path) -> dict[str, Any]:
    with (raw_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)
