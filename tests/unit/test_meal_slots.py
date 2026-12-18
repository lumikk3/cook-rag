"""席面解析回归：用户说「三菜一汤」时，系统必须真的按 3 菜 1 汤建槽位。"""
from __future__ import annotations

from cookrag.orchestrator.orchestrator import parse_course_slots


def test_three_dishes_one_soup() -> None:
    slots = parse_course_slots("想做三菜一汤，帮我配一下")
    assert len(slots) == 4
    cats = [s["categories"][0] for s in slots]
    assert cats.count("meat_dish") == 2
    assert cats.count("vegetable_dish") == 1
    assert cats.count("soup") == 1


def test_two_meat_one_veg_one_soup() -> None:
    slots = parse_course_slots("两荤一素一汤")
    assert [s["goal"] for s in slots] == ["第1道荤菜", "第2道荤菜", "第1道素菜", "第1道汤"]


def test_one_meat_one_veg() -> None:
    slots = parse_course_slots("明天带饭，想一荤一素，不要汤汤水水，推荐哪两个菜？")
    assert [s["categories"][0] for s in slots] == ["meat_dish", "vegetable_dish"]


def test_no_soup_negation() -> None:
    slots = parse_course_slots("一荤一素，别弄汤，简单点")
    assert all(s["categories"][0] != "soup" for s in slots)


def test_no_slot_pattern_returns_empty() -> None:
    assert parse_course_slots("今天吃什么") == []
    assert parse_course_slots("随便来两道好吃的") == []
