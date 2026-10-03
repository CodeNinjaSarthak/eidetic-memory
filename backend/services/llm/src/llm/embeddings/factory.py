"""Central factory for constructing embedding services based on application settings."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import Settings

from llm.embeddings.azure import AzureEmbeddingService
from llm.embeddings.base import AbstractEmbeddingService
from llm.embeddings.local import LocalEmbeddingService
from llm.embeddings.openai import OpenAIEmbeddingService


def get_embedding_service(settings: "Settings") -> AbstractEmbeddingService:
    """Construct an embedding service instance matching settings.embedding_provider.

    Args:
        settings: Application Settings instance.

    Returns:
        An instance of AbstractEmbeddingService.

    Raises:
        ValueError: If required credentials for the provider are missing or provider is unknown.
    """
    provider = settings.embedding_provider.lower()

    if provider == "local":
        return LocalEmbeddingService(
            model_name=settings.local_embedding_model,
        )
    elif provider == "azure":
        if not settings.azure_openai_api_key or not settings.azure_openai_endpoint:
            raise ValueError(
                "Azure OpenAI credentials (azure_openai_api_key, azure_openai_endpoint) "
                "are required when embedding_provider is 'azure'"
            )
        return AzureEmbeddingService(
            api_key=settings.azure_openai_api_key.get_secret_value(),
            endpoint=settings.azure_openai_endpoint,
            deployment=settings.azure_openai_deployment or "text-embedding-3-small",
        )
    elif provider == "openai":
        if not settings.openai_api_key:
            raise ValueError(
                "openai_api_key is required when embedding_provider is 'openai'"
            )
        return OpenAIEmbeddingService(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.embedding_model,
        )
    else:
        raise ValueError(f"Unsupported embedding_provider '{settings.embedding_provider}'")
