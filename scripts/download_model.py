"""Download bge-m3 (embedding) + bge-reranker-v2-m3 to ./models via HF mirror."""
from __future__ import annotations

import os
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def main() -> int:
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as e:  # pragma: no cover
        print(f"[download_model] huggingface_hub unavailable: {e}", file=sys.stderr)
        return 2
    targets = [
        ("BAAI/bge-m3", MODELS_DIR / "bge-m3"),
        ("BAAI/bge-reranker-v2-m3", MODELS_DIR / "bge-reranker-v2-m3"),
    ]
    rc = 0
    for repo, local in targets:
        try:
            print(f"[download_model] start {repo} -> {local}", flush=True)
            snapshot_download(repo_id=repo, local_dir=str(local),
                              local_dir_use_symlinks=False)
            print(f"[download_model] done {repo}", flush=True)
        except Exception as e:  # pragma: no cover
            print(f"[download_model] FAIL {repo}: {e}", flush=True)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
