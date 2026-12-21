"""唯一配置入口（规格书 1.7）：业务代码禁止 os.getenv，只从这里读。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]  # cook-rag/
CONFIG_DIR = REPO_ROOT / "config"

# 弱口令 JWT 密钥：dev/test 下仅告警，prod 下拒绝启动
_WEAK_JWT_SECRETS = frozenset({"", "change-me"})
_ALLOWED_ENVS = frozenset({"dev", "test", "prod"})
_jwt_weak_warned = False


def _warn_weak_jwt_once(env: str) -> None:
    """dev/test 下用默认密钥只发一次醒目告警（避免每次构造 Settings 都刷屏）。"""
    global _jwt_weak_warned
    if _jwt_weak_warned:
        return
    _jwt_weak_warned = True
    # DECISION: 延迟导入——settings 被几乎全项目依赖，顶层 import logging 有循环导入风险
    from .common.logging import get_logger

    get_logger("settings").warning(
        "jwt_secret_weak_dev_only",
        env=env,
        note="JWT_SECRET 仍是默认值 change-me/空，仅允许本地 dev/test；"
             "部署到任何共享或生产环境前必须替换为强随机值！",
    )


def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # 运行环境
    # DECISION: 原字段名 env 没有别名，pydantic-settings 只认 ENV，而 .env 写的是
    # COOKRAG_ENV，导致该字段一直是死配置（永远取默认 dev）。这里显式声明两个来源。
    env: str = Field(default="dev", validation_alias=AliasChoices("COOKRAG_ENV", "ENV"))
    offline_mode: bool = False
    log_level: str = "INFO"

    # 语料来源（本地路径优先）
    corpus_local_path: str = ""
    corpus_repo_url: str = "https://github.com/Anduin2017/HowToCook.git"
    corpus_commit: str = ""   # 留空 = 上游默认分支；生产/评测建议固定 commit

    # 模型
    # DECISION: 主/快模型允许来自不同厂商，各自独立 base/key（快模型两个字段留空即复用主模型）。
    # 旧变量名 LLM_API_BASE / LLM_API_KEY 保留为主模型的兼容别名，老 .env 无需迁移。
    llm_provider: str = "openai"
    llm_main_api_base: str = Field(
        default="https://api.example.com/v1",
        validation_alias=AliasChoices("LLM_MAIN_API_BASE", "LLM_API_BASE"))
    llm_main_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_MAIN_API_KEY", "LLM_API_KEY"))
    llm_model_main: str = "main-model"
    llm_fast_api_base: str = ""   # 留空 = 快模型与主模型同一厂商
    llm_fast_api_key: str = ""    # 留空 = 快模型与主模型同一把 key
    llm_model_fast: str = "fast-model"
    # 视觉理解单独一档：主/快模型是纯文本模型时，多模态请求会静默退化。
    # 三项都留空则继续复用快模型（与旧行为一致）。
    llm_vision_api_base: str = ""
    llm_vision_api_key: str = ""
    llm_model_vision: str = ""
    embed_model_path: str = "./models/bge-m3"
    rerank_model_path: str = "./models/bge-reranker-v2-m3"

    # 存储
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "rag_recipes_v1"
    es_url: str = "http://localhost:9200"
    es_index: str = "recipes_v1"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "cookrag123"
    redis_url: str = "redis://localhost:6379/0"
    pg_dsn: str = "postgresql+asyncpg://cookrag:cookrag@localhost:5432/cookrag"

    # 可观测
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # 安全
    jwt_secret: str = "change-me"
    rate_limit_rpm: int = 20
    max_input_chars: int = 2000
    eval_sample_rate: float = 0.01
    reflex_mode: str = "light"
    tenant_mode: str = "off"

    # 意图（P2）：FastText 打头，LLM 复核最多 N 次
    intent_verify_enabled: bool = True
    intent_max_retries: int = 3

    # Agent 工具循环（P0）：默认关闭，workflow 仍是默认路径；
    # 开启后复杂问题由模型自己选工具，评测可用 mode="agent" 强制走这条链路。
    agent_tool_loop: bool = False
    agent_max_steps: int = 6
    agent_max_tool_calls: int = 8
    agent_min_complexity: int = 1

    # 记忆
    user_default_id: str = "anon"
    history_max_turns: int = 12          # 送进答案生成的历史条数上限
    history_summary_trigger: int = 8      # 超过多少条开始滚动摘要
    profile_ttl_days: int = 120           # 低置信度偏好的自然过期天数
    profile_mute_ttl_days: int = 90       # 「别再提」的天数：到期自动解除，口味会变
    profile_auto_extract: bool = True     # 每轮自动抽取偏好

    # 联网检索（知识库不足时兜底）
    web_search_enabled: bool = True
    web_search_provider: str = "none"     # none | tavily | bocha | serper | duckduckgo
    web_search_api_key: str = ""
    web_search_timeout_s: float = 8.0
    web_search_max_results: int = 5
    web_search_cache_ttl_s: int = 86400
    web_search_daily_quota: int = 200     # 每天总调用上限，0 = 不限制（防配额被跑爆）

    # 开放推荐/配餐的候选池随机化；关闭后恢复固定排序，供评测与问题复现使用
    recommend_shuffle_enabled: bool = True

    # 运行期加载的 YAML 配置
    app_cfg: dict[str, Any] = {}
    retrieval_cfg: dict[str, Any] = {}
    routing_cfg: dict[str, Any] = {}
    models_cfg: dict[str, Any] = {}
    vision_cfg: dict[str, Any] = {}
    spin_cfg: dict[str, Any] = {}

    @model_validator(mode="after")
    def _validate_env_and_secret(self) -> Settings:
        """环境枚举校验 + 弱 JWT 密钥拦截（规格：生产环境拒绝用默认密钥启动）。"""
        env = (self.env or "").strip().lower()
        if env not in _ALLOWED_ENVS:
            raise ValueError(
                f"COOKRAG_ENV 只允许 dev/test/prod，收到 {self.env!r}（拒绝启动）")
        self.env = env
        if self.jwt_secret.strip() in _WEAK_JWT_SECRETS:
            if env in ("dev", "test"):
                # DECISION: dev/test 保留 change-me 可用（本地零配置起服务），但必须醒目告警
                _warn_weak_jwt_once(env)
            else:
                raise ValueError(
                    "生产环境（COOKRAG_ENV=prod）禁止使用默认 JWT_SECRET=change-me/空值，"
                    "请在 .env 中设置强随机密钥（拒绝启动）")
        return self

    def model_post_init(self, __context: Any) -> None:  # noqa: D401
        self.app_cfg = _load_yaml("app.yaml").get("app", {})
        self.retrieval_cfg = _load_yaml("retrieval.yaml").get("retrieval", {})
        raw_routing = _load_yaml("routing.yaml")
        self.routing_cfg = raw_routing.get("routing", raw_routing) or {}
        self.models_cfg = _load_yaml("models.yaml")
        self.vision_cfg = _load_yaml("vision.yaml")
        self.spin_cfg = _load_yaml("spin.yaml").get("spin", {})
        # 模型路径按仓库根解析：否则换个工作目录（CLI/重放/服务）就会找不到 ./models/*
        for attr in ("embed_model_path", "rerank_model_path"):
            value = getattr(self, attr, "")
            if value and not Path(value).is_absolute():
                setattr(self, attr, str(REPO_ROOT / value))

    # ---- app.yaml 里尚未提升为字段的运行参数（统一从这里取，避免散落硬编码） ----
    @property
    def llm_timeout_s(self) -> float:
        return float((self.app_cfg.get("timeout") or {}).get("llm_s", 30.0))

    @property
    def critic_timeout_s(self) -> float:
        return float((self.app_cfg.get("timeout") or {}).get("critic_s", 2.0))

    @property
    def tool_timeout_s(self) -> float:
        return float((self.app_cfg.get("timeout") or {}).get("tool_s", 5.0))

    @property
    def reflex_max_actions(self) -> int:
        return int((self.app_cfg.get("reflex") or {}).get("max_actions", 3))

    @property
    def sse_ping_interval_s(self) -> float:
        return float((self.app_cfg.get("sse") or {}).get("ping_interval_s", 15.0))

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

    # ---- 模型路由：快模型可独立厂商，留空则整体回落到主模型 ----
    @property
    def llm_fast_base(self) -> str:
        return self.llm_fast_api_base or self.llm_main_api_base

    @property
    def llm_fast_key(self) -> str:
        return self.llm_fast_api_key or self.llm_main_api_key

    @property
    def llm_vision_base(self) -> str:
        return self.llm_vision_api_base or self.llm_fast_base

    @property
    def llm_vision_key(self) -> str:
        return self.llm_vision_api_key or self.llm_fast_key

    @property
    def llm_configured(self) -> bool:
        """主模型 key 是否已配置（占位符 sk-xxx 视为未配置，用于降级判断）。"""
        return bool(self.llm_main_api_key) and self.llm_main_api_key != "sk-xxx"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def fixtures_dir(self) -> Path:
        return self.data_dir / "fixtures"


@lru_cache
def get_settings() -> Settings:
    return Settings()
