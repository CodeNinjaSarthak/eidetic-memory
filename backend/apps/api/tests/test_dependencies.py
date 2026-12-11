"""Tests for FastAPI dependency factories and provider selection."""

from api.dependencies import _build_llm_service

from config.settings import Settings
from llm.generation.ollama import OllamaService


def test_build_llm_service_returns_ollama_service_when_provider_is_ollama():
    settings = Settings(
        _env_file=None,
        qdrant_url="http://localhost:6333",
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3.5:4b",
    )

    llm_service = _build_llm_service(settings)
    assert isinstance(llm_service, OllamaService)
    assert llm_service.model == "qwen3.5:4b"
    assert llm_service.base_url == "http://localhost:11434/v1"
