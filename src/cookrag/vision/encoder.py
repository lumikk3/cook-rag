"""图片/文本编码器（方案 6.4）：Chinese-CLIP ViT-B/16，512 维，CPU 可跑。

权重缺失时不抛到上层：返回 `available=False`，视觉入口提示「未启用」，
纯文本链路完全不受影响（降级矩阵 6.9）。
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..common.logging import get_logger
from ..settings import REPO_ROOT, get_settings

log = get_logger("vision.encoder")

DIM = 512


class ClipEncoder:
    """本地 Chinese-CLIP。首次加载约 5–10s，之后单张 80–150ms（CPU）。"""

    name = "chinese-clip-vit-base-patch16"

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = str(model_dir)
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return Path(self.model_dir).is_dir() and any(
            p.name in ("config.json",) for p in Path(self.model_dir).glob("*"))

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import ChineseCLIPModel, ChineseCLIPProcessor

            torch.set_num_threads(max(1, (torch.get_num_threads() or 4) - 1))
            self._model = ChineseCLIPModel.from_pretrained(self.model_dir).eval()
            self._processor = ChineseCLIPProcessor.from_pretrained(self.model_dir)
            log.info("clip_loaded", model=self.model_dir)

    def encode_images(self, paths: list[str]) -> list[list[float]]:
        import torch
        from PIL import Image

        self._load()
        out: list[list[float]] = []
        with torch.no_grad():
            for p in paths:
                with Image.open(p) as im:
                    inputs = self._processor(images=im.convert("RGB"), return_tensors="pt")
                feats = self._model.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                out.append(feats[0].tolist())
        return out

    def encode_image(self, path: str) -> list[float]:
        return self.encode_images([path])[0]

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        import torch

        self._load()
        with torch.no_grad():
            inputs = self._processor(text=texts, return_tensors="pt", padding=True,
                                     truncation=True, max_length=64)
            # ChineseCLIPModel.get_text_features 在当前 transformers 版本里 pooled_output 为 None，
            # 这里按官方实现走：取 CLS 位 + text_projection，数值与图文对齐一致
            txt = self._model.text_model(input_ids=inputs["input_ids"],
                                         attention_mask=inputs["attention_mask"],
                                         token_type_ids=inputs.get("token_type_ids"))
            feats = self._model.text_projection(txt[0][:, 0])
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.tolist()


class RemoteEncoder:
    """兼容 CLIP 接口的远程编码（可选，配置 vision.encoder=remote 时用）。"""

    name = "remote"

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def encode_image(self, path: str) -> list[float]:
        import base64

        import httpx

        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        r = httpx.post(f"{self.base_url}/encode/image",
                       json={"image_b64": b64},
                       headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                       timeout=30.0)
        r.raise_for_status()
        return r.json()["embedding"]

    def encode_images(self, paths: list[str]) -> list[list[float]]:
        return [self.encode_image(p) for p in paths]


@lru_cache
def get_encoder():
    cfg = get_settings().vision_cfg.get("vision", {})
    kind = str(cfg.get("encoder", "local"))
    if kind == "remote" and cfg.get("remote_base_url"):
        return RemoteEncoder(str(cfg["remote_base_url"]), str(cfg.get("remote_api_key", "")))
    model_dir = cfg.get("model_dir") or "models/chinese-clip-vit-base-patch16"
    path = Path(model_dir)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return ClipEncoder(path)
