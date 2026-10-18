"""Tests for local persistent Qdrant memory store implementation."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from config.settings import Settings
from storage.models import MemoryFact
from storage.qdrant import QdrantMemoryStore


@pytest.fixture
def local_store_path(tmp_path):
    return str(tmp_path / "test_local_qdrant_db")


async def test_local_qdrant_client_initialization(local_store_path: str) -> None:
    """Test local Qdrant client initialization with path."""
    store = QdrantMemoryStore(
        path=local_store_path,
        collection_name="test_init_col",
        embedding_dimension=1536,
    )
    assert store._collection_name == "test_init_col"
    assert store._embedding_dimension == 1536

    await store._ensure_collection()
    collections = await store._client.get_collections()
    names = {c.name for c in collections.collections}
    assert "test_init_col" in names
    await store._client.close()


def test_persistent_path_configuration(local_store_path: str) -> None:
    """Test creating QdrantMemoryStore from settings configured with local mode and path."""
    settings = Settings(
        _env_file=None,
        qdrant_mode="local",
        qdrant_local_path=local_store_path,
        qdrant_collection_name="custom_local_collection",
        embedding_dimension=1536,
        llm_provider="ollama",
        embedding_provider="openai",
        openai_api_key="sk-test-key",
    )
    assert settings.qdrant_mode == "local"
    assert settings.qdrant_local_path == local_store_path

    store = QdrantMemoryStore.from_settings(settings)
    assert store._collection_name == "custom_local_collection"
    assert store._embedding_dimension == 1536


async def test_local_qdrant_collection_creation(local_store_path: str) -> None:
    """Test collection creation with vector parameters and payload indexes in local mode."""
    store = QdrantMemoryStore(
        path=local_store_path,
        collection_name="locomo_eval_test",
        embedding_dimension=1536,
    )
    await store._ensure_collection()

    info = await store._client.get_collection("locomo_eval_test")
    assert info is not None
    await store._client.close()


async def test_local_qdrant_retrieval_with_speaker_filtering(local_store_path: str) -> None:
    """Test vector retrieval filtering by speaker in local Qdrant."""
    store = QdrantMemoryStore(
        path=local_store_path,
        collection_name="test_speaker_col",
        embedding_dimension=4,
    )

    fact_caroline = MemoryFact(
        user_id="user_locomo",
        content="Caroline loves vanilla tea.",
        embedding=[1.0, 0.0, 0.0, 0.0],
        metadata={"speaker": "Caroline"},
    )
    fact_melanie = MemoryFact(
        user_id="user_locomo",
        content="Melanie prefers espresso.",
        embedding=[1.0, 0.0, 0.0, 0.0],
        metadata={"speaker": "Melanie"},
    )

    await store.upsert(fact_caroline)
    await store.upsert(fact_melanie)

    results_caroline = await store.search(
        user_id="user_locomo",
        query_embedding=[1.0, 0.0, 0.0, 0.0],
        top_k=10,
        speaker="Caroline",
    )
    assert len(results_caroline) == 1
    assert results_caroline[0].metadata.get("speaker") == "Caroline"
    assert results_caroline[0].content == "Caroline loves vanilla tea."

    results_melanie = await store.search(
        user_id="user_locomo",
        query_embedding=[1.0, 0.0, 0.0, 0.0],
        top_k=10,
        speaker="Melanie",
    )
    assert len(results_melanie) == 1
    assert results_melanie[0].metadata.get("speaker") == "Melanie"
    assert results_melanie[0].content == "Melanie prefers espresso."

    await store._client.close()


async def test_local_qdrant_retrieval_with_no_speaker_filtering(local_store_path: str) -> None:
    """Test vector retrieval with no speaker filter returns facts from all speakers."""
    store = QdrantMemoryStore(
        path=local_store_path,
        collection_name="test_no_speaker_col",
        embedding_dimension=4,
    )

    fact1 = MemoryFact(
        user_id="user_all",
        content="Turn 1 from speaker A",
        embedding=[0.5, 0.5, 0.0, 0.0],
        metadata={"speaker": "SpeakerA"},
    )
    fact2 = MemoryFact(
        user_id="user_all",
        content="Turn 2 from speaker B",
        embedding=[0.5, 0.5, 0.0, 0.0],
        metadata={"speaker": "SpeakerB"},
    )

    await store.upsert(fact1)
    await store.upsert(fact2)

    results_all = await store.search(
        user_id="user_all",
        query_embedding=[0.5, 0.5, 0.0, 0.0],
        top_k=10,
        speaker=None,
    )
    assert len(results_all) == 2
    speakers = {r.metadata.get("speaker") for r in results_all}
    assert speakers == {"SpeakerA", "SpeakerB"}

    await store._client.close()


async def test_local_qdrant_persistence_across_reinitialization(local_store_path: str) -> None:
    """Test data persisted on disk remains accessible after client reinitialization."""
    store1 = QdrantMemoryStore(
        path=local_store_path,
        collection_name="persistent_test_col",
        embedding_dimension=4,
    )
    fact = MemoryFact(
        id="a1b2c3d4-e5f6-7890-abcd-ef1234567890",
        user_id="user_persist",
        content="Persistent fact saved across reinitialization.",
        embedding=[0.1, 0.2, 0.3, 0.4],
        metadata={"speaker": "Alice"},
    )
    await store1.upsert(fact)
    await store1._client.close()

    # Reinitialize store using the same disk path
    store2 = QdrantMemoryStore(
        path=local_store_path,
        collection_name="persistent_test_col",
        embedding_dimension=4,
    )
    retrieved = await store2.get("a1b2c3d4-e5f6-7890-abcd-ef1234567890", "user_persist")
    assert retrieved is not None
    assert retrieved.content == "Persistent fact saved across reinitialization."

    search_results = await store2.search(
        user_id="user_persist",
        query_embedding=[0.1, 0.2, 0.3, 0.4],
        top_k=5,
    )
    assert len(search_results) == 1
    assert search_results[0].id == "a1b2c3d4-e5f6-7890-abcd-ef1234567890"

    await store2._client.close()


def test_cloud_configuration_still_working_unchanged() -> None:
    """Test Qdrant Cloud configuration works unchanged."""
    settings = Settings(
        _env_file=None,
        qdrant_mode="cloud",
        qdrant_url="https://xyz.aws.cloud.qdrant.io",
        qdrant_api_key=SecretStr("test-cloud-key"),
        qdrant_collection_name="cloud_collection",
        embedding_dimension=1536,
        llm_provider="claude",
        anthropic_api_key=SecretStr("sk-ant-key"),
        embedding_provider="openai",
        openai_api_key=SecretStr("sk-openai-key"),
    )
    assert settings.qdrant_mode == "cloud"
    assert settings.qdrant_url == "https://xyz.aws.cloud.qdrant.io"

    store = QdrantMemoryStore.from_settings(settings)
    assert store._collection_name == "cloud_collection"
    assert store._embedding_dimension == 1536


async def test_local_qdrant_speaker_suffixed_user_id_retrieval(local_store_path: str) -> None:
    """Regression test: verify retrieving with speaker-suffixed user_id (e.g. locomo_eval_conv_26_caroline) matches base points."""
    store = QdrantMemoryStore(
        path=local_store_path,
        collection_name="test_suffixed_user_col",
        embedding_dimension=4,
    )
    fact = MemoryFact(
        id="c1c2c3c4-e5f6-7890-abcd-ef1234567890",
        user_id="locomo_eval_conv_26",
        content="Caroline loves vanilla tea.",
        embedding=[1.0, 0.0, 0.0, 0.0],
        metadata={"speaker": "Caroline"},
    )
    await store.upsert(fact)

    results = await store.search(
        user_id="locomo_eval_conv_26_caroline",
        query_embedding=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
    )
    assert len(results) == 1
    assert results[0].id == "c1c2c3c4-e5f6-7890-abcd-ef1234567890"
    assert results[0].content == "Caroline loves vanilla tea."

    retrieved = await store.get("c1c2c3c4-e5f6-7890-abcd-ef1234567890", "locomo_eval_conv_26_caroline")
    assert retrieved is not None
    assert retrieved.content == "Caroline loves vanilla tea."

