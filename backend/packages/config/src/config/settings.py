"""Centralized application settings loaded from environment variables."""

from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide configuration loaded from environment variables.

    All services import their configuration from this single source of truth.
    Sensitive values use SecretStr to prevent accidental logging.
    """

    model_config = SettingsConfigDict(
        env_file=".env.development",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    # LLM Provider
    llm_provider: Literal["claude", "gemini", "azure", "groq", "openai", "ollama"] = "azure"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"

    # Claude
    anthropic_api_key: SecretStr | None = None

    # Gemini
    google_api_key: SecretStr | None = None

    # Groq
    groq_api_key: SecretStr | None = None

    # Jina
    jina_api_key: SecretStr | None = None

    # Azure OpenAI
    azure_openai_api_key: SecretStr | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment: str | None = None

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1"

    # Qdrant
    qdrant_mode: Literal["cloud", "local"] = "cloud"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str = "./local_qdrant_db"
    qdrant_collection_name: str = "eidetic_memories"

    # Embedding model
    embedding_provider: Literal["azure", "openai", "local"] = "azure"
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dimension: int = Field(default=1536, gt=0)

    # Memory pipeline
    memory_extraction_model: str = "gemini-2.0-flash"
    recency_window: int = Field(default=10, gt=0)
    similarity_top_k: int = Field(default=30, gt=0)

    # API
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, gt=0, lt=65536)
    api_env: Literal["development", "production", "test"] = "development"
    cors_allowed_origins: str = "http://localhost:3000"

    # Eval
    eval_llm_judge_model: str = "gemini-2.0-flash"

    # Demo access control
    demo_username: SecretStr | None = None
    demo_password: SecretStr | None = None
    demo_only_mode: bool = False
    demo_daily_query_limit: int = Field(default=200, gt=0)
    demo_per_ip_minute_limit: int = Field(default=10, gt=0)

    @model_validator(mode="after")
    def _validate_provider_credentials(self) -> "Settings":
        """Ensure the selected LLM provider and vector store have required credentials."""
        if self.qdrant_mode == "cloud" and not self.qdrant_url:
            raise ValueError("qdrant_url is required when qdrant_mode is 'cloud'")

        if self.llm_provider == "claude" and not self.anthropic_api_key:
            raise ValueError(
                "anthropic_api_key is required when llm_provider is 'claude'"
            )

        if self.llm_provider == "gemini" and not self.google_api_key:
            raise ValueError("google_api_key is required when llm_provider is 'gemini'")

        if self.llm_provider == "azure":
            missing = [
                name
                for name, val in [
                    ("azure_openai_api_key", self.azure_openai_api_key),
                    ("azure_openai_endpoint", self.azure_openai_endpoint),
                    ("azure_openai_deployment", self.azure_openai_deployment),
                ]
                if not val
            ]
            if missing:
                raise ValueError(
                    f"azure provider requires all of: azure_openai_api_key, "
                    f"azure_openai_endpoint, azure_openai_deployment. "
                    f"Missing: {', '.join(missing)}"
                )

        if self.llm_provider == "groq" and not self.groq_api_key:
            raise ValueError("groq_api_key is required when llm_provider is 'groq'")

        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError("openai_api_key is required when llm_provider is 'openai'")

        if self.embedding_provider in ("azure", "openai") and self.embedding_dimension != 1536:
            raise ValueError(
                f"embedding_dimension must be 1536 for text-embedding-3-small "
                f"(got {self.embedding_dimension})"
            )

        if self.llm_provider != "ollama":
            if self.embedding_provider == "azure":
                missing = [
                    name
                    for name, val in [
                        ("azure_openai_api_key", self.azure_openai_api_key),
                        ("azure_openai_endpoint", self.azure_openai_endpoint),
                    ]
                    if not val
                ]
                if missing:
                    raise ValueError(
                        f"embedding_provider='azure' requires: azure_openai_api_key, "
                        f"azure_openai_endpoint. Missing: {', '.join(missing)}"
                    )

            if self.embedding_provider == "openai" and not self.openai_api_key:
                raise ValueError(
                    "openai_api_key is required when embedding_provider is 'openai'"
                )

        if self.embedding_provider == "local":
            if self.embedding_dimension == 1536 and self.local_embedding_model == "BAAI/bge-base-en-v1.5":
                self.embedding_dimension = 768

        return self
