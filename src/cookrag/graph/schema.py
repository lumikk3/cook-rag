"""图 schema 常量唯一来源（方案 4.1 / 决策 D1）。

关系类型统一英文：Neo4j 的关系类型不能参数化，中文还得每处加反引号，
新增关系越多拼字符串越容易出错。JSONL 里同时保留 `rel_type`（机器用）
与 `relation_zh`（人读、报告用），两边不冲突。
"""
from __future__ import annotations

SCHEMA_VERSION = "graph-v2"

# ---- 节点标签 ----
DISH = "Dish"
INGREDIENT = "Ingredient"
TOOL = "Tool"
TECHNIQUE = "Technique"
CATEGORY = "Category"
FLAVOR = "Flavor"
COMMUNITY = "Community"

# ---- 关系类型（英文，唯一来源）----
USES = "USES"
NEEDS_TOOL = "NEEDS_TOOL"
BELONGS_TO = "BELONGS_TO"
USES_TECHNIQUE = "USES_TECHNIQUE"
HAS_FLAVOR = "HAS_FLAVOR"
SUBSTITUTE_OF = "SUBSTITUTE_OF"
ALIAS_OF = "ALIAS_OF"
HAS_MEMBER = "HAS_MEMBER"
PARENT_COMMUNITY = "PARENT_COMMUNITY"

REL_ZH: dict[str, str] = {
    USES: "用了",
    NEEDS_TOOL: "需要工具",
    BELONGS_TO: "属于分类",
    USES_TECHNIQUE: "用到技法",
    HAS_FLAVOR: "口味",
    SUBSTITUTE_OF: "可替代",
    ALIAS_OF: "是别名",
    HAS_MEMBER: "包含",
    PARENT_COMMUNITY: "上级社区",
}

# 白名单：两跳扩展只沿这几类走。ALIAS_OF 不扩（一菜能连出半库），
# SUBSTITUTE_OF 单独走替代模板。
EXPAND_WHITELIST: tuple[str, ...] = (USES, NEEDS_TOOL, USES_TECHNIQUE, BELONGS_TO, HAS_FLAVOR)
ALL_REL_TYPES: tuple[str, ...] = tuple(REL_ZH)
EVIDENCED_REL_TYPES: tuple[str, ...] = (USES, NEEDS_TOOL, BELONGS_TO, USES_TECHNIQUE,
                                       HAS_FLAVOR, SUBSTITUTE_OF, ALIAS_OF)

# 技法词表：步骤动词命中即建边（方案 4.2）
TECHNIQUES: tuple[str, ...] = ("炒", "炖", "蒸", "煮", "炸", "煎", "烤", "焖", "烧",
                               "拌", "腌", "卤", "烩")

# 口味词表：词 → 归一后的 Flavor 名
FLAVOR_WORDS: dict[str, str] = {
    "辣": "辣", "麻辣": "辣", "香辣": "辣", "微辣": "辣", "辣椒": "辣",
    "酸甜": "酸甜", "糖醋": "酸甜", "酸辣": "酸甜",
    "清淡": "清淡", "爽口": "清淡", "解腻": "清淡",
    "重口": "重口", "浓郁": "重口", "下饭": "重口",
    "鲜": "鲜", "鲜美": "鲜", "鲜香": "鲜",
}

# 社区层级（决策 D2：L1/L2 走 LLM，L0 走模板）
LEVELS: tuple[str, ...] = ("L0", "L1", "L2")
SUMMARY_LLM_LEVELS: tuple[str, ...] = ("L1", "L2")

# 约束索引（幂等创建）
CONSTRAINTS: tuple[str, ...] = (
    "CREATE CONSTRAINT dish_id IF NOT EXISTS FOR (d:Dish) REQUIRE d.dish_id IS UNIQUE",
    "CREATE CONSTRAINT ing_norm IF NOT EXISTS FOR (i:Ingredient) REQUIRE i.norm IS UNIQUE",
    "CREATE CONSTRAINT tool_name IF NOT EXISTS FOR (t:Tool) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT tech_name IF NOT EXISTS FOR (k:Technique) REQUIRE k.name IS UNIQUE",
    "CREATE CONSTRAINT cat_name IF NOT EXISTS FOR (c:Category) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT flav_name IF NOT EXISTS FOR (f:Flavor) REQUIRE f.name IS UNIQUE",
    "CREATE CONSTRAINT comm_id IF NOT EXISTS FOR (m:Community) REQUIRE m.community_id IS UNIQUE",
    "CREATE INDEX ing_name IF NOT EXISTS FOR (i:Ingredient) ON (i.name)",
    "CREATE INDEX comm_level IF NOT EXISTS FOR (m:Community) ON (m.level)",
)


def node_key(label: str) -> str:
    """各标签的主键属性名。"""
    return {
        DISH: "dish_id",
        INGREDIENT: "norm",
        TOOL: "name",
        TECHNIQUE: "name",
        CATEGORY: "name",
        FLAVOR: "name",
        COMMUNITY: "community_id",
    }[label]


def is_whitelisted(rel_type: str) -> bool:
    return rel_type in ALL_REL_TYPES