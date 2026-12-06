from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_mode: Literal["local", "prod"] = "local"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_domain: str = "localhost"

    # Hong Kong MySQL 8.4 LTS
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "rag_hub_dev"
    db_use_ssl: bool = False

    # Qdrant (embedded path in local mode; HTTP URL in prod mode)
    qdrant_local_path: str = "./data/qdrant"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "rag_child_chunks"
    embedding_dimension: int = 1024

    # Redis (prod mode)
    redis_url: str = "redis://redis:6379/0"

    # DeepSeek LLM
    deepseek_base_url: str = "https://tokenrhythm.studio/v1"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-v4.1-flash-1017"
    deepseek_timeout_seconds: float = 60.0

    # Bailian Embedding / Rerank / OCR
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v4"
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    rerank_api_key: str = ""
    rerank_model: str = "gte-rerank-v2"
    vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_api_key: str = ""
    vlm_model: str = "qwen-vl-ocr"

    rerank_refusal_threshold: float = 0.35
    rrf_k: int = 60

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="mysql+asyncmy",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            query={"charset": "utf8mb4"},
        )

    @property
    def db_connect_args(self) -> dict[str, Any]:
        return {"ssl": True} if self.db_use_ssl else {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
