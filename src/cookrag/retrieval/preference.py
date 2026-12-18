"""画像偏好 → 检索排序词。

只负责把「用户明确说过的菜系/口味」扩展成可用于文本匹配的词，不做硬过滤；
命中只作为确定性预排的小加权，不改变用户的主食材/时间/厨具约束。
"""
from __future__ import annotations

# 菜系词表是检索扩展，不是菜谱数据；只收常见家常菜系及其等价说法。
_CUISINE_TERMS: dict[str, tuple[str, ...]] = {
    "湘菜": ("湘味", "湖南", "湖南风味"),
    "湖南菜": ("湘菜", "湘味", "湖南风味"),
    "川菜": ("川味", "四川", "红油"),
    "四川菜": ("川菜", "川味", "红油"),
    "粤菜": ("粤味", "广东", "广式"),
    "广东菜": ("粤菜", "粤味", "广式"),
    "鲁菜": ("鲁味", "山东"),
    "苏菜": ("苏味", "江苏", "淮扬"),
    "浙菜": ("浙味", "浙江", "杭帮"),
    "闽菜": ("闽味", "福建"),
    "徽菜": ("徽味", "安徽"),
    "东北菜": ("东北风味", "东北"),
    "西北菜": ("西北风味", "陕西", "新疆"),
    "云贵菜": ("云南", "贵州", "酸辣"),
    "家常菜": ("家常",),
}

# 口味词扩展；宁少勿滥，避免「辣」把整库都抬起来。
_FLAVOR_TERMS: dict[str, tuple[str, ...]] = {
    "辣": ("麻辣", "香辣", "鲜辣", "酸辣", "微辣", "辣椒"),
    "麻辣": ("麻辣", "花椒", "麻椒", "辣椒"),
    "清淡": ("清蒸", "白灼", "少油", "爽口"),
    "酸甜": ("糖醋", "番茄", "酸辣"),
    "咸香": ("酱香", "红烧", "卤味"),
    "蒜香": ("蒜蓉", "大蒜", "蒜末"),
    "鲜": ("鲜香", "高汤", "鲜嫩"),
}


def _add(out: list[str], values: tuple[str, ...] | list[str]) -> None:
    for value in values:
        text = str(value or "").strip()
        if text and text not in out:
            out.append(text)


def preference_terms(items: list[dict] | None) -> list[str]:
    """从已确认的画像条目生成排序用词；未确认的推测项不参与排序。"""
    out: list[str] = []
    for item in items or []:
        if (item.get("status") or "active") != "active":
            continue
        kind = str(item.get("kind") or "")
        value = str(item.get("value") or "").strip()
        if not value or kind not in ("cuisine", "like", "flavor"):
            continue
        _add(out, [value])
        _add(out, _CUISINE_TERMS.get(value, ()))
        _add(out, _FLAVOR_TERMS.get(value, ()))
    return out[:16]
