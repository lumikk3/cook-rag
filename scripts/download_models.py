"""下载本地模型权重（规格 4.4 / 阻断项）。

huggingface.co 在境内超时，走 HF 镜像端点 hf-mirror.com。
用法：python scripts/download_models.py [--repo BAAI/bge-m3] [--dir ./models]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 在导入 huggingface_hub 前设置镜像端点
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def download(repo: str, local_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    print(f"downloading {repo} -> {local_dir} (endpoint={os.environ['HF_ENDPOINT']})",
          flush=True)
    path = snapshot_download(
        repo_id=repo,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        ignore_patterns=["*.DS_Store", "imgs/*", "*.png", "*.jpg", "*.jpeg",
                         "model_card.md", "*.onnx", "onnx/*"],
        max_workers=4,
    )
    return Path(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="BAAI/bge-m3")
    ap.add_argument("--dir", default="./models")
    args = ap.parse_args()
    target = Path(args.dir) / args.repo.split("/")[-1]
    done = download(args.repo, target)
    # 校验关键权重文件存在
    safetensors = list(done.glob("*.safetensors"))
    bins = list(done.glob("pytorch_model*.bin"))
    if not safetensors and not bins:
        print(f"ERROR: no weight file found under {done}", file=sys.stderr)
        return 1
    print(f"OK: {args.repo} downloaded to {done}")
    print(f"weights: {[p.name for p in safetensors + bins]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
