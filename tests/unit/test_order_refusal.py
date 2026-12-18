"""代下单请求必须明确拒绝，不能被「外卖」这个词带进联网/推荐流程。"""
from __future__ import annotations

from cookrag.orchestrator.orchestrator import _ORDER_ASK


def test_order_requests_match() -> None:
    assert _ORDER_ASK.search("今天太累了，你直接帮我点一份外卖送到家吧。")
    assert _ORDER_ASK.search("帮我订个位，今晚两个人")


def test_normal_cooking_requests_do_not_match() -> None:
    assert not _ORDER_ASK.search("那你帮我推荐个20分钟能做的晚饭，行吧？")
    assert not _ORDER_ASK.search("顺路要买哪些菜，列个简单的清单？")
    assert not _ORDER_ASK.search("外卖太贵，我想自己做饭")
