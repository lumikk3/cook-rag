"""图片描述生成（方案 6.2 `image_captions.jsonl`）：一次性花钱，落盘缓存。"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from pathlib import Path

from ..common.logging import get_logger

log = get_logger("vision.caption")

PROMPT_VERSION = "cap-v1"

_SYS = ("你是菜谱图片标注员。只根据图片内容说话，看不清就不要编。严格输出 JSON，不要多余文字。")
_USER = ("给这张菜谱图示写一条可用于检索的简短描述，只输出 JSON："
         '{"dish_guess":"最可能的菜名，不确定就空字符串",'
         '"visible_ingredients":["看得到的主要食材"],'
         '"cooking_clues":["能看出来的做法特征，如家常炒制/芡汁较少"],'
         '"caption":"一句话中文描述，40 字以内"}。'
         "如果图里不是食物或有人物，把 dish_guess 置空、caption 写「非菜品图」。")


def _b64(path: Path) -> tuple[str, str]:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return base64.b64encode(path.read_bytes()).decode(), mime


async def caption_one(path: Path) -> dict:
    from ..llm.client import get_llm

    b64, mime = _b64(path)
    raw = await get_llm().generate_mm(_SYS, _USER, image_b64=b64, mime=mime, fast=True)
    m = raw.find("{")
    if m < 0:
        return {}
    try:
        data = json.loads(raw[m:raw.rfind("}") + 1])
    except json.JSONDecodeError:
        return {}
    data["model"] = "fast"
    data["prompt_version"] = PROMPT_VERSION
    return data


async def caption_paths(paths: list[Path], cache: dict[str, dict],
                        concurrency: int = 4) -> dict[str, dict]:
    """并发跑 VLM 描述；失败的条目直接跳过（不阻塞建库）。"""
    sem = asyncio.Semaphore(concurrency)
    done = dict(cache)

    async def _one(p: Path) -> None:
        key = str(p)
        if key in done:
            return
        async with sem:
            try:
                got = await caption_one(p)
                if got:
                    done[key] = got
            except Exception as exc:  # noqa: BLE001
                log.warning("caption_failed", path=p.name, error=str(exc)[:100])

    await asyncio.gather(*[_one(p) for p in paths])
    return done
