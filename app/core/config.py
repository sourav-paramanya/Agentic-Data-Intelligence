"""Application settings loaded from environment variables via pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    APP_NAME: str = "Agentic Data Intelligence"
    APP_ENV: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    # Internal App State Database (PostgreSQL)
    APP_DATABASE_URI: str = Field(
        default="postgresql+psycopg://adi_user:adi_password@localhost:5432/adi_app",
        description="PostgreSQL URI for internal app state, PostgresSaver, and optional pgvector.",
    )

    # Target Business / Analytics SQL Database (Read-Only)
    SQL_DATABASE_URI: str = Field(
        default="sqlite:///./data/sample_analytics.db",
        description="Target analytics SQL URI (PostgreSQL, MySQL, DuckDB, or SQLite).",
    )
    SQL_QUERY_TIMEOUT_SEC: int = Field(default=15, ge=1, le=300)
    MAX_SQL_ROWS: int = Field(default=50_000, ge=1, le=500_000)
    MAX_DF_MEMORY_MB: int = Field(default=100, ge=1, le=2048)

    # Vector Database Connector
    VECTOR_DB_PROVIDER: Literal["chroma", "pgvector"] = "chroma"
    VECTOR_COLLECTION_NAME: str = "adi_documents"
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    CHROMA_HOST: str | None = None
    CHROMA_PORT: int = 8001

    # Document Ingestion & Domain Knowledge Base
    DOCS_SOURCE_DIR: str = "./data/docs"
    KNOWLEDGE_DB_DIR: str = "./app/knowledge_db"
    CHUNK_SIZE_CHARS: int = Field(default=1200, ge=200, le=8000)
    CHUNK_OVERLAP_CHARS: int = Field(default=200, ge=0, le=2000)

    # Embedding & Reranking
    EMBEDDING_PROVIDER: Literal["fastembed", "openai"] = "fastembed"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = Field(default=384, ge=64, le=4096)

    # LLM Provider & Dual-Tier Routing
    LLM_PROVIDER: Literal[
        "openai", "anthropic", "google_genai", "ollama", "openai_compatible"
    ] = "openai"
    LLM_API_KEY: SecretStr | None = None
    LLM_BASE_URL: str | None = None
    FAST_LLM_MODEL: str = "gpt-4o-mini"
    REASONING_LLM_MODEL: str = "gpt-4o"
    LLM_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=2.0)

    # Cache & Python Sandbox
    REDIS_URL: str | None = None
    DATAFRAME_CACHE_TTL_SEC: int = Field(default=1800, ge=60, le=86400)
    PYTHON_SANDBOX_TIMEOUT_SEC: int = Field(default=15, ge=1, le=120)

    # Agent Controls
    AGENT_RECURSION_LIMIT: int = Field(default=12, ge=4, le=30)
    MAX_TOOL_ITERATIONS: int = Field(default=4, ge=1, le=10)
    MEMORY_WINDOW_TURNS: int = Field(default=6, ge=2, le=20)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
