"""Embedding service interfaces and factory."""

from llm.embeddings.azure import AzureEmbeddingService
from llm.embeddings.base import AbstractEmbeddingService, EmbeddingError
from llm.embeddings.factory import get_embedding_service
from llm.embeddings.gemini import GeminiEmbeddingService
from llm.embeddings.local import LocalEmbeddingService
from llm.embeddings.openai import OpenAIEmbeddingService

__all__ = [
    "AbstractEmbeddingService",
    "AzureEmbeddingService",
    "EmbeddingError",
    "GeminiEmbeddingService",
    "LocalEmbeddingService",
    "OpenAIEmbeddingService",
    "get_embedding_service",
]
