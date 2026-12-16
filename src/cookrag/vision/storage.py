"""上传图片的落盘与清理（方案 6.8）：剥 EXIF、改 uuid 名、24h TTL。"""
from __future__ import annotations

import hashlib
import io
import time
import uuid
from pathlib import Path
from typing import Any

from ..common.logging import get_logger
from ..settings import REPO_ROOT, get_settings

log = get_logger("vision.storage")


def _vcfg() -> dict[str, Any]:
    return get_settings().vision_cfg.get("vision", {})


def upload_dir() -> Path:
    raw = str(_vcfg().get("upload_dir", "data/uploads"))
    p = Path(raw)
    if not p.is_absolute():
        p = REPO_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_upload(data: bytes, suffix: str = ".jpg") -> dict:
    """存图并返回元信息。EXIF（含 GPS）在重编码时被丢弃，文件名换 uuid。"""
    from PIL import Image

    cfg = _vcfg()
    max_bytes = int(cfg.get("max_bytes", 5 * 1024 * 1024))
    if len(data) > max_bytes:
        raise ValueError(f"图片超过 {max_bytes // 1024 // 1024} MB 限制")
    with Image.open(io.BytesIO(data)) as img:
        im = img.convert("RGB")
        w, h = im.size
        if max(w, h) < 120:
            raise ValueError("图片太小（长边需 ≥120px）")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92, optimize=True)
        clean = buf.getvalue()
        thumb = _thumb(im, int(cfg.get("thumb_long_edge", 640)))

    image_id = "up_" + uuid.uuid4().hex[:16]
    d = upload_dir()
    full = d / f"{image_id}.jpg"
    small = d / f"{image_id}_thumb.jpg"
    full.write_bytes(clean)
    small.write_bytes(thumb)
    return {"image_id": image_id, "path": str(full), "thumb": str(small),
            "width": w, "height": h, "bytes": len(clean),
            "sha256": hashlib.sha256(clean).hexdigest(), "ts": time.time()}


def _thumb(im, long_edge: int) -> bytes:
    from PIL import Image

    w, h = im.size
    scale = long_edge / max(w, h)
    if scale < 1:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                       getattr(Image, "Resampling", Image).LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue()


def resolve(image_id: str, thumb: bool = False) -> Path | None:
    """按 image_id 找上传图（只允许本地落盘图，不做任意路径拼接）。"""
    if not image_id or "/" in image_id or ".." in image_id:
        return None
    d = upload_dir()
    name = f"{image_id}_thumb.jpg" if thumb else f"{image_id}.jpg"
    p = d / name
    return p if p.is_file() else None


def cleanup(ttl_hours: float | None = None) -> int:
    cfg = _vcfg()
    ttl = float(ttl_hours if ttl_hours is not None else cfg.get("ttl_hours", 24)) * 3600
    cutoff = time.time() - ttl
    removed = 0
    for p in upload_dir().glob("up_*.jpg"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            continue
    if removed:
        log.info("uploads_cleaned", removed=removed, ttl_hours=ttl / 3600)
    return removed


def delete(image_id: str) -> None:
    for thumb in (False, True):
        p = resolve(image_id, thumb=thumb)
        if p:
            try:
                p.unlink()
            except OSError:
                pass
