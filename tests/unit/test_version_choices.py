"""同名多版本：用户问「好几个版本该看哪个」时要先给选项，而不是默认取第一个。"""
from __future__ import annotations

from cookrag.orchestrator.orchestrator import _version_choices


def test_mentions_versions_explicitly() -> None:
    got = _version_choices("我想做鸡蛋羹，看到有鸡蛋羹、微波炉鸡蛋羹、蒸水蛋好几个版本，我该看哪个？")
    assert "微波炉鸡蛋羹" in got
    assert "鸡蛋羹" in got
    assert "蒸水蛋" in got


def test_versions_by_common_root() -> None:
    got = _version_choices("我想做红烧肉，怎么有南派、徽派、湖南家常和简易四个版本？第一次做选哪个？")
    assert {"南派红烧肉", "徽派红烧肉", "湖南家常红烧肉", "简易红烧肉"} <= set(got)


def test_plain_dish_question_not_clarified() -> None:
    assert _version_choices("红烧肉怎么做？") == []
    assert _version_choices("太阳蛋、溏心蛋、完美水煮蛋有什么区别？我想吃流心的选哪个？") == []
