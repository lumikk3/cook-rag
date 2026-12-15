"""跨模块数据模型（规格书 3.2 / 5.2）。禁止用裸 dict 传递，字段不增不减。"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class IntentType(str, Enum):
    RECIPE_RECOMMEND = "recipe_recommend"
    RECIPE_DETAIL = "recipe_detail"
    INGREDIENT_SUBSTITUTE = "ingredient_substitute"
    PORTION_CALC = "portion_calc"
    MEAL_PLAN = "meal_plan"
    KNOWLEDGE_QUERY = "knowledge_query"
    PREFERENCE_UPDATE = "preference_update"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"


class Entities(BaseModel):
    ingredients: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    servings: int | None = None
    time_limit: int | None = None  # 分钟
    flavor: list[str] | None = None
    tools: list[str] = Field(default_factory=list)
    dish_name: str | None = None
    step_index: int | None = None


class Hit(BaseModel):
    dish_id: str
    chunk_id: str | None = None
    channel: Literal["vector", "keyword", "graph", "community", "colbert"]
    kind: Literal["chunk", "triple", "community"] = "chunk"
    community_id: str | None = None
    score: float
    reason: str = ""


class ClarifyOption(BaseModel):
    """引导式追问的可点选方向：label 展示，value 作为用户下一轮输入。"""

    label: str
    value: str


class IntentResult(BaseModel):
    type: IntentType
    confidence: float
    entities: Entities = Field(default_factory=Entities)
    need_clarify: bool = False
    clarify_question: str | None = None
    clarify_options: list[ClarifyOption] = Field(default_factory=list)
    # P2 意图链路：来源与复核记录，便于链路页与评估归因
    source: Literal["fasttext", "llm", "rule", "fallback"] = "rule"
    fasttext_conf: float | None = None
    margin: float | None = None
    attempts: int = 0
    verify_chain: list[dict] = Field(default_factory=list)
    unclear: bool = False


class PlanStep(BaseModel):
    id: str
    goal: str
    tool: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "done", "failed"] = "pending"


class Citation(BaseModel):
    dish_id: str
    display_name: str
    source_path: str
    step_index: int | None = None
    # kb=本地菜谱库；web=联网检索（前端需要显著标注“未核实”）
    source: Literal["kb", "web"] = "kb"
    url: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str | None = None
    # 长期画像按 user_id 隔离；缺省走匿名画像
    user_id: str | None = None
    stream: bool = True


# ---- 菜谱结构化 Schema（规格书 3.2）----
class Ingredient(BaseModel):
    name: str
    amount: float | None = None  # 原文"适量"时为 None
    unit: str | None = None      # "适量"/"少许"原样存这里
    group: str = "主料"            # 主料 / 配料 / 调料 / 香料 / 辅料
    optional: bool = False
    raw: str = ""                  # 原文行，便于追溯


class Step(BaseModel):
    index: int
    action: str
    duration_minutes: int | None = None
    heat: str | None = None
    doneness: str | None = None


class Recipe(BaseModel):
    dish_id: str
    name: str
    display_name: str
    category: list[str] = Field(default_factory=list)
    cuisine: list[str] = Field(default_factory=list)
    flavor: list[str] = Field(default_factory=list)
    servings: int | None = None
    time_minutes: int | None = None
    difficulty: int | None = None      # 1-5
    tools: list[str] = Field(default_factory=list)
    ingredients: list[Ingredient] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)
    intro: str = ""
    source_path: str
    parse_warnings: list[str] = Field(default_factory=list)
    sha256: str = ""


# ---- 块（规格书 3.4）----
class Chunk(BaseModel):
    chunk_id: str
    dish_id: str
    kind: Literal["dish_card", "ingredient_block", "step_block",
                  "tips_block", "knowledge_block"]
    text: str
    parent_path: list[str] = Field(default_factory=list)  # [category, name]
    meta: dict[str, Any] = Field(default_factory=dict)


# ---- 工具结果（规格书 5.4 / 14.7）----
class ToolResult(BaseModel):
    ok: bool
    data: Any = None
    error_type: str | None = None
    message: str = ""
    retryable: bool = False
    suggest: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    trace: dict[str, Any] | None = None


# ---- 证据（规格书 10.8）----
class SourceRef(BaseModel):
    dish_id: str
    chunk_id: str | None = None
    step_index: int | None = None
    path: str = ""


class Evidence(BaseModel):
    evidence_id: str
    kind: Literal["chunk", "triple", "community"]
    text: str
    source: SourceRef
    score: float
    channel: str


# ---- 检索过滤（规格书 5.4 Filters）----
class Filters(BaseModel):
    include_ingredients: list[str] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list)
    category: list[str] = Field(default_factory=list)
    max_time_minutes: int | None = None
    max_difficulty: int | None = None
    tools: list[str] = Field(default_factory=list)
    tenant_id: str = "default"


# ---- 健康检查（规格书 5.3）----
class ReadyCheck(BaseModel):
    ok: bool
    latency_ms: int | None = None
    mode: str | None = None
    error: str | None = None


class ReadyzResponse(BaseModel):
    ok: bool
    checks: dict[str, ReadyCheck]


# ---- 统一响应包络（规格书 5.1）----
class ErrorBody(BaseModel):
    code: str
    message: str
    retryable: bool = False


class Envelope(BaseModel):
    ok: bool
    data: Any = None
    error: ErrorBody | None = None
    trace_id: str
    degraded: bool = False
