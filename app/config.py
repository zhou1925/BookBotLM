"""Centralized configuration for BookBotLM AI Agent Harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    gemini_api_key: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    telegram_token: str = ""
    telegram_webhook_secret: str = ""

    collection_name: str = "chat_collection"
    embedding_model: str = "text-embedding-004"
    embedding_dimensions: int = 768
    llm_model: str = "gemini-2.5-flash-lite"

    # Harness execution controls
    max_iterations: int = 5
    max_tool_calls: int = 8
    harness_timeout_seconds: float = 45.0
    min_retrieval_score: float = 0.35
    default_top_k: int = 5

    # Memory & context management
    memory_db_path: str = "data/harness_memory.db"
    max_recent_turns: int = 8
    compaction_trigger_turns: int = 16

    # Guardrails
    max_query_chars: int = 2000
    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "Settings":
        """Build settings from environment variables."""
        if load_env_file:
            load_dotenv()

        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            qdrant_url=os.getenv("QDRANT_DB_URL", ""),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
            telegram_token=os.getenv("TELEGRAM_TOKEN", ""),
            telegram_webhook_secret=os.getenv("TELEGRAM_WEBHOOK_SECRET", ""),
            collection_name=os.getenv("QDRANT_COLLECTION_NAME", "chat_collection"),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004"),
            embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", 768),
            llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash-lite"),
            max_iterations=_env_int("HARNESS_MAX_ITERATIONS", 5),
            max_tool_calls=_env_int("HARNESS_MAX_TOOL_CALLS", 8),
            harness_timeout_seconds=_env_float("HARNESS_TIMEOUT_SECONDS", 45.0),
            min_retrieval_score=_env_float("HARNESS_MIN_RETRIEVAL_SCORE", 0.35),
            default_top_k=_env_int("HARNESS_DEFAULT_TOP_K", 5),
            memory_db_path=os.getenv("MEMORY_DB_PATH", "data/harness_memory.db"),
            max_recent_turns=_env_int("MEMORY_MAX_RECENT_TURNS", 8),
            compaction_trigger_turns=_env_int("MEMORY_COMPACTION_TRIGGER", 16),
            max_query_chars=_env_int("GUARDRAIL_MAX_QUERY_CHARS", 2000),
            rate_limit_requests=_env_int("RATE_LIMIT_REQUESTS", 20),
            rate_limit_window_seconds=_env_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        )

    def validate_core(self, require_telegram: bool = False) -> None:
        """Validate that required credentials are present before running services."""
        missing: list[str] = []
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if not self.qdrant_url:
            missing.append("QDRANT_DB_URL")
        if require_telegram and not self.telegram_token:
            missing.append("TELEGRAM_TOKEN")

        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}"
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings.from_env()
