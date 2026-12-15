"""自解释规则的冒烟测试：窄规则不能吞掉真知识问答。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cookrag.agentic.explain import explain, is_explain_request, tail_hint  # noqa: E402

SNAP = {
    "intent": "recipe_recommend", "source": "kb", "channels": ["vector", "keyword", "colbert"],
    "candidates": [
        {"dish_id": "meat_dish/黄焖鸡", "name": "黄焖鸡", "rank": 1, "score": 0.831,
         "channels": ["vector", "keyword"]},
        {"dish_id": "meat_dish/酱牛肉", "name": "酱牛肉", "rank": 2, "score": 0.712,
         "channels": ["keyword"]},
    ],
    "constraints": ["微辣", "30分钟内"],
    "judge": {"verdict": "relevant", "action": "accept", "reasons": ["exact_dish_match"]},
}

CASES = [
    ("为什么首要推荐黄焖鸡，而不是检索里的第一位酱牛肉", True),
    ("凭什么把黄焖鸡排第一", True),
    ("刚才那道为什么排在前面", True),
    ("为什么焯水要冷水下锅，热水下锅和冷水下锅分别有什么后果", False),
    ("为什么我的糖醋排骨会发苦", False),
    ("地三鲜怎么做", False),
]


def main() -> int:
    bad = 0
    for q, expect in CASES:
        got = is_explain_request(q, SNAP)
        flag = "OK " if got == expect else "FAIL"
        if got != expect:
            bad += 1
        print(f"{flag} {got!s:5} expect={expect!s:5} {q}")
    text, ok = explain("为什么首要推荐黄焖鸡，而不是第一位酱牛肉", SNAP)
    print("\n--- 解释正文（ok=%s）---\n%s" % (ok, text))
    print("\n--- 末尾一句 ---\n%s" % tail_hint(SNAP))
    text2, ok2 = explain("为什么先推荐佛跳墙", SNAP)
    print("\n--- 名字对不上 ---\n%s" % text2)
    text3, ok3 = explain("为什么先推荐这道", None)
    print("\n--- 无快照 ---\n%s" % text3)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())