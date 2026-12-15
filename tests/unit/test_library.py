"""知识库目录单测：卡片简介清洗 / 原文读取与目录穿越防护 / 分类归组。"""
from __future__ import annotations

from pathlib import Path

from cookrag.api import routes_library as lib


def test_clean_intro_strips_markdown_noise() -> None:
    raw = "![农家一碗香成品](/农家一碗香成品.jpg)\n\n农家一碗香是一道**香辣**下饭的湘菜，五...\n- 用料简单"
    got = lib._clean_intro(raw)
    assert "![" not in got and "](/" not in got
    assert "**" not in got
    assert got.startswith("农家一碗香是一道香辣下饭的湘菜")
    assert len(got) <= 64


def test_clean_intro_keeps_link_text_and_first_sentence() -> None:
    got = lib._clean_intro("详见[官方菜谱](https://x.com/a)。后面还有一句。")
    assert got == "详见官方菜谱"


def test_clean_intro_empty() -> None:
    assert lib._clean_intro("") == ""
    assert lib._clean_intro("```\ncode only\n```") == ""


def test_read_doc_rejects_traversal(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "dishes").mkdir()
    (root / "dishes" / "ok.md").write_text("正文", encoding="utf-8")
    outside = tmp_path / "secret.txt"          # 语料根之外的文件
    outside.write_text("不该被读到", encoding="utf-8")
    monkeypatch.setattr(lib, "_corpus_roots", lambda: [root])

    body, resolved = lib._read_doc("dishes/ok.md")
    assert body == "正文" and resolved is not None

    for bad in ("../secret.txt", "..\\secret.txt", str(outside), "/etc/passwd", "..%2Fsecret.txt"):
        assert lib._read_doc(bad) == (None, None), bad
    # 编码后的 `..` 不会自己变成真实路径，但仍不该读到根外文件
    assert lib._read_doc("..%2F..%2Fsecret.txt") == (None, None)


def test_item_shape_and_tips_kind() -> None:
    dish = lib._item({
        "dish_id": "meat_dish/乡村啤酒鸭",
        "name": "乡村啤酒鸭",
        "category": ["meat_dish"],
        "intro": "鸭肉与啤酒同炖。第二句",
        "time_minutes": 60,
        "difficulty": 4,
    })
    assert dish["category"] == "meat_dish" and dish["kind"] == "dish"
    assert dish["intro"] == "鸭肉与啤酒同炖"
    assert dish["tips_sub"] is None

    tip = lib._item({
        "dish_id": "tips/advanced/糖色的炒制",
        "name": "糖色的炒制",
        "category": ["tips"],
        "intro": "",
    })
    assert tip["kind"] == "tips" and tip["tips_sub"] == "advanced"
    assert lib.TIPS_SUB_LABEL["advanced"] == "进阶技巧"
