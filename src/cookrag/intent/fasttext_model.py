"""FastText 意图识别器（P2）。

训练语料放在 data/eval/golden_intent_train.jsonl，模型产物 models/fasttext_intent.bin。
加载失败/文件缺失时抛出 False，由上层退回规则分类器——服务不会因为模型没训练过就起不来。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..common.logging import get_logger
from ..settings import REPO_ROOT, get_settings

log = get_logger("intent.fasttext")

_MODEL: object | None = None
_MODEL_PATH = REPO_ROOT / "models" / "fasttext_intent.bin"
_PUNCT = re.compile(r"[，。！？、,.!?；;：:\"'“”‘’（）()\[\]【】\s]")


def normalize(text: str) -> str:
    return _PUNCT.sub("", (text or "").strip().lower())


def model_path() -> Path:
    return _MODEL_PATH


def available() -> bool:
    return _MODEL_PATH.exists()


def get_model():
    """返回已加载的 fasttext 模型；不可用时 None（调用方必须能处理）。"""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not _MODEL_PATH.exists():
        return None
    try:
        import fasttext
        load_path = _MODEL_PATH
        if not str(_MODEL_PATH).isascii():
            import shutil
            import tempfile
            tmp = Path(tempfile.gettempdir()) / "cookrag_ft" / "intent_load.bin"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_MODEL_PATH, tmp)
            load_path = tmp
        _MODEL = fasttext.load_model(str(load_path))
        return _MODEL
    except Exception as exc:  # noqa: BLE001
        log.warning("fasttext_load_failed", error=str(exc)[:120])
        return None


def train(train_path: Path | None = None, out_path: Path | None = None,
          epoch: int = 25, lr: float = 0.5) -> dict:
    """训练并落盘，返回 {'labels': n, 'samples': n, 'path': str}。"""
    import fasttext

    settings = get_settings()
    train_path = train_path or (settings.data_dir / "eval" / "golden_intent_train.jsonl")
    out_path = out_path or _MODEL_PATH
    rows = [json.loads(line) for line in train_path.open(encoding="utf-8") if line.strip()]
    # fasttext 在 Windows 上打不开含中文的路径，训练/落盘都先走临时 ASCII 目录再复制回来
    import shutil
    import tempfile
    tmpdir = Path(tempfile.gettempdir()) / "cookrag_ft"
    tmpdir.mkdir(parents=True, exist_ok=True)
    tmp = tmpdir / "train.txt"
    labels: set[str] = set()
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            label = r["label"]
            labels.add(label)
            f.write(f"__label__{label} {normalize(r['query'])}\n")
    model = fasttext.train_supervised(input=str(tmp), epoch=epoch, lr=lr,
                                      wordNgrams=1, minn=2, maxn=4, loss="softmax")
    tmp_model = tmpdir / "intent.bin"
    model.save_model(str(tmp_model))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_model, out_path)
    return {"labels": len(labels), "samples": len(rows), "path": str(out_path)}


def _patch_numpy() -> None:
    """fasttext-wheel 的 predict 用了 np.array(..., copy=False)，在 numpy 2.x 下直接抛 ValueError。

    这里把 fasttext 模块里引用的 numpy 换成一个薄包装：`array(obj, copy=False)` 走 `asarray`。
    只影响 fasttext 内部的这一处调用，不改动全局 numpy。
    """
    try:
        import numpy as np
        from fasttext import FastText as _FT
    except Exception:  # noqa: BLE001
        return
    if getattr(_FT, "_np_patched", False):
        return

    class _NpShim:
        def __getattr__(self, name):
            return getattr(np, name)

        def array(self, obj, *args, **kwargs):
            kwargs.pop("copy", None)
            return np.asarray(obj)

    _FT.np = _NpShim()
    _FT._np_patched = True


def predict(query: str, k: int = 3) -> tuple[str, float, float, list[tuple[str, float]]]:
    """返回 (top1 标签, top1 概率, top1-top2 间距, top3 候选)。不可用时标签为空串。"""
    model = get_model()
    if model is None or not query.strip():
        return "", 0.0, 0.0, []
    _patch_numpy()
    labels, probs = model.predict(normalize(query), k=k)
    cands = [(str(lbl).replace("__label__", ""), float(p)) for lbl, p in zip(labels, probs, strict=True)]
    if not cands:
        return "", 0.0, 0.0, []
    top1, p1 = cands[0]
    p2 = cands[1][1] if len(cands) > 1 else 0.0
    return top1, p1, p1 - p2, cands
