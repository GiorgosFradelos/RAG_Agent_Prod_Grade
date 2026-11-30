"""App settings, read from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which providers to use
    embed_provider: Literal["gemini", "azure"] = "gemini"
    llm_provider: Literal["groq", "azure"] = "groq"

    # Gemini (embeddings) and Groq (LLM)
    gemini_api_key: SecretStr | None = None
    gemini_embed_model: str = "models/gemini-embedding-001"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    # Azure OpenAI (optional, needs `uv sync --extra azure`)
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embed_deployment: str | None = None
    azure_openai_embed_model: str = "text-embedding-3-small"

    # Must match the embedding model's output size (gemini-embedding-001 → 3072)
    embed_dim: int = 3072

    # Embedding quota per minute (Gemini free tier, kept slightly below the real limit)
    embed_tpm_limit: int = 25_000
    embed_rpm_limit: int = 80

    # Chunking and retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5

    # Qdrant. Use ":memory:" for an in-process database (tests, experiments)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "docs"

    # App
    inngest_app_id: str = "rag_app"
    inngest_dev: bool = True  # False in production: Inngest Cloud with signed requests
    upload_dir: Path = Path("uploads")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def secret(value: SecretStr | None) -> str | None:
    """Unwrap a secret only at the point where a client needs it."""
    return value.get_secret_value() if value else None
