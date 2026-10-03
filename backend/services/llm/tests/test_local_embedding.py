"""Unit tests for local embedding service, factory, settings, and Qdrant dimension validation."""

from unittest.mock import AsyncMock, MagicMock
import pytest

from config.settings import Settings
from llm.embeddings.azure import AzureEmbeddingService
from llm.embeddings.factory import get_embedding_service
from llm.embeddings.local import LocalEmbeddingService
from llm.embeddings.openai import OpenAIEmbeddingService
from storage.qdrant import QdrantMemoryStore


# 1. Local embedding service can be constructed without an API key.
def test_local_embedding_service_construction_without_api_key() -> None:
    service = LocalEmbeddingService(model_name="BAAI/bge-base-en-v1.5")
    assert service.model_name == "BAAI/bge-base-en-v1.5"
    assert service._model is None  # Lazy loading check


# 2. Provider factory selects local service when EMBEDDING_PROVIDER=local.
def test_factory_selects_local_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    settings = Settings()
    service = get_embedding_service(settings)
    assert isinstance(service, LocalEmbeddingService)
    assert service.model_name == "BAAI/bge-base-en-v1.5"


# 3. Provider factory still selects Azure/OpenAI correctly.
def test_factory_selects_azure_and_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "azure")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    settings_azure = Settings()
    service_azure = get_embedding_service(settings_azure)
    assert isinstance(service_azure, AzureEmbeddingService)

    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings_openai = Settings()
    service_openai = get_embedding_service(settings_openai)
    assert isinstance(service_openai, OpenAIEmbeddingService)


# 4. Local embedding output has the expected dimension (using mocked SentenceTransformer).
@pytest.mark.asyncio
async def test_local_embedding_dimension() -> None:
    service = LocalEmbeddingService(model_name="test-model")
    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 768
    mock_model.encode.return_value = MagicMock(tolist=lambda: [0.1] * 768)
    service._model = mock_model

    assert service.dimension == 768
    vec = await service.embed("hello world")
    assert len(vec) == 768


# 5. Batch embedding preserves ordering and output count.
@pytest.mark.asyncio
async def test_batch_embedding_order_and_count() -> None:
    service = LocalEmbeddingService(model_name="test-model")
    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 4
    mock_model.encode.return_value = [
        MagicMock(tolist=lambda: [1.0, 0.0, 0.0, 0.0]),
        MagicMock(tolist=lambda: [0.0, 2.0, 0.0, 0.0]),
        MagicMock(tolist=lambda: [0.0, 0.0, 3.0, 0.0]),
    ]
    service._model = mock_model

    texts = ["one", "two", "three"]
    vectors = await service.embed_batch(texts)
    assert len(vectors) == 3
    assert vectors[0] == [1.0, 0.0, 0.0, 0.0]
    assert vectors[1] == [0.0, 2.0, 0.0, 0.0]
    assert vectors[2] == [0.0, 0.0, 3.0, 0.0]


# 6. Empty input behavior matches existing abstraction.
@pytest.mark.asyncio
async def test_empty_input_behavior() -> None:
    service = LocalEmbeddingService(model_name="test-model")
    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 768
    service._model = mock_model

    empty_vec = await service.embed("")
    assert len(empty_vec) == 768
    assert all(v == 0.0 for v in empty_vec)

    empty_batch = await service.embed_batch([])
    assert empty_batch == []


# 7. Settings accept local embedding provider without external credentials.
def test_settings_accept_local_without_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    settings = Settings()
    assert settings.embedding_provider == "local"
    assert settings.embedding_dimension == 768


# 8. Existing external-provider validation is unchanged.
def test_external_provider_validation_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "azure")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "azure")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="azure provider requires"):
        Settings()

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="openai_api_key is required"):
        Settings()


# 9. Qdrant collection dimension is derived/validated correctly on matching size.
@pytest.mark.asyncio
async def test_qdrant_collection_matching_dimension() -> None:
    mock_client = AsyncMock()
    mock_col = MagicMock()
    mock_col.name = "eidetic_memories"
    mock_client.get_collections.return_value = MagicMock(collections=[mock_col])

    mock_info = MagicMock()
    mock_vec = MagicMock()
    mock_vec.size = 768
    mock_info.config.params.vectors = mock_vec
    mock_client.get_collection.return_value = mock_info

    store = QdrantMemoryStore(
        url="http://localhost:6333",
        collection_name="eidetic_memories",
        embedding_dimension=768,
    )
    store._client = mock_client
    QdrantMemoryStore._initialized = False

    await store._ensure_collection()  # should pass without error


# 10. Dimension mismatch produces a clear error instead of silently querying incompatible vectors.
@pytest.mark.asyncio
async def test_qdrant_collection_dimension_mismatch_error() -> None:
    mock_client = AsyncMock()
    mock_col = MagicMock()
    mock_col.name = "eidetic_memories"
    mock_client.get_collections.return_value = MagicMock(collections=[mock_col])

    mock_info = MagicMock()
    mock_vec = MagicMock()
    mock_vec.size = 1536
    mock_info.config.params.vectors = mock_vec
    mock_client.get_collection.return_value = mock_info

    store = QdrantMemoryStore(
        url="http://localhost:6333",
        collection_name="eidetic_memories",
        embedding_dimension=768,
    )
    store._client = mock_client
    QdrantMemoryStore._initialized = False

    with pytest.raises(
        ValueError,
        match="Qdrant collection 'eidetic_memories' has vector dimension 1536, but the configured embedding dimension is 768",
    ):
        await store._ensure_collection()
