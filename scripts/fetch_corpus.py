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


def _clone_remote(url: str, dest: Path, commit: str = "") -> Path:
    """稀疏检出 dishes/ 与 tips/；给了 commit 就固定到该版本。"""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if commit:
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", "--no-checkout",
                        url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set",
                        "dishes", "tips"], check=True)
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1",
                        "origin", commit], check=True)
        subprocess.run(["git", "-C", str(dest), "-c", "advice.detachedHead=false",
                        "checkout", "--detach", "FETCH_HEAD"], check=True)
    else:
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", url, str(dest)],
                       check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set",
                        "dishes", "tips"], check=True)
    return dest


def _git_head(path: Path) -> str:
    # 本地目录可能位于本项目仓库里；不加 .git 判断会误把主项目 commit 记成语料版本。
    if not (path / ".git").exists():
        return ""
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _copy_corpus(source: Path, raw_dir: Path) -> tuple[int, set[str]]:
    """把 source 下 dishes/ 与 tips/ 的 .md 复制到 raw_dir，保留相对路径。

    返回 (复制数, 目标侧相对路径集合)，供镜像同步判断孤儿文件。
    """
    count = 0
    copied: set[str] = set()
    for sub in ("dishes", "tips"):
        src_base = source / sub
        if not src_base.exists():
            continue
        for md in src_base.rglob("*.md"):
            rel = md.relative_to(source)
            dst = raw_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, dst)
            copied.add(rel.as_posix())
            count += 1
    return count, copied


def _prune_orphans(raw_dir: Path, copied: set[str]) -> int:
    """镜像同步：删除 raw_dir 下源里已不存在的 .md（只清 dishes/、tips/ 子树）。

    DECISION: data/raw 是 gitignore 的可重建产物（README 声明可随时删重跑），
    删掉的菜若残留会继续进 manifest → 每次复制后按源做差量清理。
    只遍历 dishes/tips 两个子树且只删 .md，避免误删 manifest.json、_src_clone 等其他内容。
    """
    removed = 0
    for sub in ("dishes", "tips"):
        base = raw_dir / sub
        if not base.exists():
            continue
        for md in base.rglob("*.md"):
            if md.relative_to(raw_dir).as_posix() not in copied:
                md.unlink()
                removed += 1
    return removed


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
        if settings.corpus_commit:
            print(f"[fetch] 从远端克隆: {settings.corpus_repo_url} @ {settings.corpus_commit}")
        else:
            print(f"[fetch] 从远端克隆: {settings.corpus_repo_url}（未设置 CORPUS_COMMIT，"
                  "将使用上游 HEAD，结果不可复现）")
        source = _clone_remote(settings.corpus_repo_url, raw_dir / "_src_clone",
                               settings.corpus_commit)

    n, copied = _copy_corpus(source, raw_dir)
    removed = _prune_orphans(raw_dir, copied)
    source_commit = settings.corpus_commit or _git_head(source)
    manifest = build_manifest(raw_dir, source_commit)
    write_manifest(raw_dir, manifest)
    print(f"[fetch] 复制 {n} 个 md；清理孤儿 {removed} 个；commit={source_commit or '—'}；"
          f"digest={manifest['corpus_digest'][:12]}；manifest: "
          f"files={len(manifest['files'])} excluded={len(manifest['excluded'])}")
    for ex in manifest["excluded"][:10]:
        print(f"  excluded: {ex['path']} ({ex['reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
