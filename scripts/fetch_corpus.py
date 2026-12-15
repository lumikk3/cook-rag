"""拉取语料到 data/raw 并生成 manifest（T1 验收入口）。

用法：python scripts/fetch_corpus.py
- 设置 CORPUS_LOCAL_PATH 时从本地目录复制（离线环境）
- 未设置时从 GitHub 稀疏检出 dishes/ 与 tips/
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

# 让脚本能直接 import cookrag（未 pip install -e 时也能用）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cookrag.ingest.manifest import build_manifest, write_manifest  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


def _clone_remote(url: str, dest: Path) -> Path:
    """稀疏检出 dishes/ 与 tips/ 到 dest。"""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "dishes", "tips"], check=True)
    return dest


def _copy_corpus(source: Path, raw_dir: Path) -> int:
    """把 source 下 dishes/ 与 tips/ 的 .md 复制到 raw_dir，保留相对路径。"""
    count = 0
    for sub in ("dishes", "tips"):
        src_base = source / sub
        if not src_base.exists():
            continue
        for md in src_base.rglob("*.md"):
            rel = md.relative_to(source)
            dst = raw_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, dst)
            count += 1
    return count


def main() -> int:
    settings = get_settings()
    raw_dir = settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    if settings.corpus_local_path:
        source = Path(settings.corpus_local_path)
        if not source.exists():
            print(f"[fetch] CORPUS_LOCAL_PATH 不存在: {source}", file=sys.stderr)
            return 1
        print(f"[fetch] 从本地语料复制: {source}")
    else:
        print(f"[fetch] 从远端克隆: {settings.corpus_repo_url}")
        source = _clone_remote(settings.corpus_repo_url, raw_dir / "_src_clone")

    n = _copy_corpus(source, raw_dir)
    manifest = build_manifest(raw_dir)
    write_manifest(raw_dir, manifest)
    print(f"[fetch] 复制 {n} 个 md；manifest: files={len(manifest['files'])} "
          f"excluded={len(manifest['excluded'])}")
    for ex in manifest["excluded"][:10]:
        print(f"  excluded: {ex['path']} ({ex['reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
