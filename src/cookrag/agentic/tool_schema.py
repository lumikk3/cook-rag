"""给模型看的工具 schema（OpenAI function calling 格式）。

不直接把内部 Tool.spec() 全量暴露：参数、枚举和描述需要面向模型写清楚，
并且只开放只读/受控工具。`write_memory` 的 user_id 由服务端注入，不让模型填。
"""
from __future__ import annotations

_FILTERS = {
    "type": "object",
    "description": "检索过滤条件，能推断出来的才填",
    "properties": {
        "category": {"type": "array", "items": {"type": "string"},
                     "description": "类目：meat_dish/vegetable_dish/aquatic/soup/staple/"
                                    "breakfast/drink/dessert/condiment"},
        "include_ingredients": {"type": "array", "items": {"type": "string"},
                                "description": "必须包含的食材"},
        "exclude_ingredients": {"type": "array", "items": {"type": "string"},
                                "description": "必须排除的食材/忌口"},
        "max_time_minutes": {"type": "integer", "description": "最长烹饪时间（分钟）"},
        "max_difficulty": {"type": "integer", "description": "最高难度 1-5"},
        "tools": {"type": "array", "items": {"type": "string"},
                  "description": "必须用到的厨具，如 微波炉/空气炸锅"},
    },
}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_recipes",
            "description": "按语义/食材/类目/时间检索本地菜谱库，返回菜名、dish_id、时间、"
                           "难度、用料摘要。需要推荐或找菜时先调它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问句，尽量保留用户原话"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5"},
                    "include_knowledge": {"type": "boolean",
                                          "description": "是否同时检索厨房技巧/常识"},
                    "filters": _FILTERS,
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe_by_id",
            "description": "按 dish_id 取某道菜的完整原文（用料、步骤、小贴士）。dish_id 必须来自 "
                           "search_recipes 的结果，不能自己编。",
            "parameters": {
                "type": "object",
                "properties": {"dish_id": {"type": "string"}},
                "required": ["dish_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_substitutes",
            "description": "查某食材的可替代方案；必须有证据才回答。",
            "parameters": {
                "type": "object",
                "properties": {"ingredient": {"type": "string"}},
                "required": ["ingredient"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_portion",
            "description": "按人数换算某道菜的用料用量；需要 dish_id 和人数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_id": {"type": "string"},
                    "servings": {"type": "integer", "description": "人数"},
                },
                "required": ["dish_id", "servings"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "meal_plan",
            "description": "生成配餐计划（早/午/晚餐），按天和餐数检索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "天数，默认 1"},
                    "meals": {"type": "integer", "description": "每天几餐，默认 3"},
                    "filters": _FILTERS,
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pool_recipes",
            "description": "按类目直接从语料池取样，绕过语义匹配；适合「想吃硬菜」这类"
                           "语料里没有的词。",
            "parameters": {
                "type": "object",
                "properties": {
                    "categories": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer"},
                    "exclude": {"type": "array", "items": {"type": "string"}},
                    "max_time": {"type": "integer"},
                },
                "required": ["categories"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "本地库没有可靠结果时联网检索。返回结果必须标注「来自网络、未核实」。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "查预定义的库存/价格/做饭历史表；template 为空时按关键词自动选模板。",
            "parameters": {
                "type": "object",
                "properties": {
                    "template": {"type": "string"},
                    "keyword": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_memory",
            "description": "用户明确要求「记住」某个口味偏好时写入长期画像。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "偏好类型，如 dislike/allergy"},
                    "value": {"type": "string", "description": "偏好内容"},
                },
                "required": ["key", "value"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
