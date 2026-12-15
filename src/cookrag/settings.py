"""唯一配置入口（规格书 1.7）：业务代码禁止 os.getenv，只从这里读。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]  # cook-rag/
CONFIG_DIR = REPO_ROOT / "config"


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
    )

    # 运行环境
    env: str = "dev"
    offline_mode: bool = False
    log_level: str = "INFO"

    # 语料来源（本地路径优先）
    corpus_local_path: str = ""
    corpus_repo_url: str = "https://github.com/Anduin2017/HowToCook.git"

    # 模型
    llm_provider: str = "openai"
    llm_api_base: str = "https://api.example.com/v1"
    llm_api_key: str = ""
    llm_model_main: str = "main-model"
    llm_model_fast: str = "fast-model"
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

    # 记忆
    user_default_id: str = "anon"
    history_max_turns: int = 12          # 送进答案生成的历史条数上限
    history_summary_trigger: int = 8      # 超过多少条开始滚动摘要
    profile_ttl_days: int = 120           # 低置信度偏好的自然过期天数
    profile_auto_extract: bool = True     # 每轮自动抽取偏好

    # 联网检索（知识库不足时兜底）
    web_search_enabled: bool = True
    web_search_provider: str = "none"     # none | tavily | bocha | serper | duckduckgo
    web_search_api_key: str = ""
    web_search_timeout_s: float = 8.0
    web_search_max_results: int = 5
    web_search_cache_ttl_s: int = 86400
    web_search_daily_quota: int = 200     # 每天总调用上限，0 = 不限制（防配额被跑爆）

    # 运行期加载的 YAML 配置
    app_cfg: dict[str, Any] = {}
    retrieval_cfg: dict[str, Any] = {}
    models_cfg: dict[str, Any] = {}
    vision_cfg: dict[str, Any] = {}
    spin_cfg: dict[str, Any] = {}

    def model_post_init(self, __context: Any) -> None:  # noqa: D401
        self.app_cfg = _load_yaml("app.yaml").get("app", {})
        self.retrieval_cfg = _load_yaml("retrieval.yaml").get("retrieval", {})
        self.models_cfg = _load_yaml("models.yaml")
        self.vision_cfg = _load_yaml("vision.yaml")
        self.spin_cfg = _load_yaml("spin.yaml").get("spin", {})
        # 模型路径按仓库根解析：否则换个工作目录（CLI/重放/服务）就会找不到 ./models/*
        for attr in ("embed_model_path", "rerank_model_path"):
            value = getattr(self, attr, "")
            if value and not Path(value).is_absolute():
                setattr(self, attr, str(REPO_ROOT / value))

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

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
