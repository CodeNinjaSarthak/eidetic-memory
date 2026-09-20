"""Tests for the abstract memory store contract using an in-memory fake."""

from __future__ import annotations

from datetime import UTC, datetime


import pytest

from config.settings import Settings
from storage.base import AbstractMemoryStore
from storage.models import MemoryFact, MemorySearchResult
from storage.qdrant import QdrantMemoryStore


class FakeMemoryStore(AbstractMemoryStore):
    """In-memory implementation of AbstractMemoryStore for testing."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self._facts: dict[str, MemoryFact] = {}
        self.scores: dict[str, float] = scores or {}

    async def upsert(self, fact: MemoryFact) -> None:
        """Store or overwrite a fact by its id."""
        self._facts[fact.id] = fact

    async def search(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Return all facts for the given user, ignoring embeddings."""
        facts = [f for f in self._facts.values() if f.user_id == user_id]
        if speaker is not None:
            facts = [f for f in facts if f.metadata.get("speaker") == speaker]
        if session_id is not None:
            facts = [f for f in facts if f.session_id == session_id]
        return facts[:top_k]

    async def search_scored(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        """Return search results with their configured test similarity scores."""
        facts = await self.search(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=top_k,
            speaker=speaker,
            session_id=session_id,
        )
        return [
            MemorySearchResult(fact=f, score=self.scores.get(f.id, 1.0))
            for f in facts
        ]


    async def get(self, memory_id: str, user_id: str) -> MemoryFact | None:
        """Retrieve a fact by id if it belongs to the given user."""
        fact = self._facts.get(memory_id)
        if fact is None or fact.user_id != user_id:
            return None
        return fact

    async def delete(self, memory_id: str, user_id: str) -> None:
        """Delete a fact by id if it belongs to the given user."""
        fact = self._facts.get(memory_id)
        if fact is not None and fact.user_id == user_id:
            del self._facts[memory_id]

    async def list(
        self,
        user_id: str,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Return facts for a user, optionally filtered by speaker or session_id."""
        facts = [f for f in self._facts.values() if f.user_id == user_id]
        if speaker is not None:
            facts = [f for f in facts if f.metadata.get("speaker") == speaker]
        if session_id is not None:
            facts = [f for f in facts if f.session_id == session_id]
        facts.sort(key=lambda f: f.created_at, reverse=True)
        return facts

    async def list_all(self, user_id: str) -> list[MemoryFact]:
        """Return all facts for a user, ordered by created_at descending."""
        return await self.list(user_id=user_id)



@pytest.fixture
def store() -> FakeMemoryStore:
    """Provide a fresh FakeMemoryStore for each test."""
    return FakeMemoryStore()


def _make_fact(
    user_id: str = "user-1",
    content: str = "test fact",
    **kwargs: object,
) -> MemoryFact:
    """Create a MemoryFact with sensible defaults."""
    return MemoryFact(user_id=user_id, content=content, **kwargs)


async def test_upserted_fact_can_be_retrieved_by_id(store: FakeMemoryStore) -> None:
    fact = _make_fact()

    await store.upsert(fact)
    retrieved = await store.get(fact.id, "user-1")

    assert retrieved is not None
    assert retrieved.id == fact.id
    assert retrieved.content == "test fact"


async def test_get_returns_none_for_nonexistent_memory(store: FakeMemoryStore) -> None:
    result = await store.get("nonexistent-id", "user-1")

    assert result is None


async def test_get_returns_none_when_user_id_does_not_match(
    store: FakeMemoryStore,
) -> None:
    fact = _make_fact(user_id="user-1")
    await store.upsert(fact)

    result = await store.get(fact.id, "user-999")

    assert result is None


async def test_deleted_fact_cannot_be_retrieved(store: FakeMemoryStore) -> None:
    fact = _make_fact()
    await store.upsert(fact)

    await store.delete(fact.id, "user-1")
    result = await store.get(fact.id, "user-1")

    assert result is None


async def test_list_all_returns_only_facts_belonging_to_user(
    store: FakeMemoryStore,
) -> None:
    fact_a = _make_fact(user_id="user-1", content="fact A")
    fact_b = _make_fact(user_id="user-2", content="fact B")
    await store.upsert(fact_a)
    await store.upsert(fact_b)

    results = await store.list_all("user-1")

    assert len(results) == 1
    assert results[0].user_id == "user-1"


async def test_list_all_returns_facts_ordered_by_created_at_descending(
    store: FakeMemoryStore,
) -> None:
    older = _make_fact(
        content="older",
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    newer = _make_fact(
        content="newer",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    await store.upsert(older)
    await store.upsert(newer)

    results = await store.list_all("user-1")

    assert results[0].content == "newer"
    assert results[1].content == "older"


async def test_search_returns_facts_for_correct_user_only(
    store: FakeMemoryStore,
) -> None:
    fact_a = _make_fact(user_id="user-1", content="fact A")
    fact_b = _make_fact(user_id="user-2", content="fact B")
    await store.upsert(fact_a)
    await store.upsert(fact_b)

    results = await store.search("user-1", query_embedding=[0.1, 0.2])

    assert len(results) == 1
    assert results[0].user_id == "user-1"


async def test_upsert_overwrites_existing_fact_with_same_id(
    store: FakeMemoryStore,
) -> None:
    fact = _make_fact(content="original")
    await store.upsert(fact)

    updated = fact.model_copy(update={"content": "updated"})
    await store.upsert(updated)
    retrieved = await store.get(fact.id, "user-1")

    assert retrieved is not None
    assert retrieved.content == "updated"


def test_qdrant_store_is_constructable_from_settings() -> None:
    """QdrantMemoryStore.from_settings wires all Settings fields correctly."""
    settings = Settings(
        _env_file=None,
        qdrant_url="http://localhost:6333",
        qdrant_api_key="test-key",
        qdrant_collection_name="test-collection",
        embedding_dimension=1536,
        llm_provider="claude",
        anthropic_api_key="sk-ant-test",
        embedding_provider="openai",
        openai_api_key="sk-openai-test",
    )

    store = QdrantMemoryStore.from_settings(settings)

    assert store._collection_name == "test-collection"
    assert store._embedding_dimension == 1536


async def test_fact_metadata_survives_store_roundtrip(store: FakeMemoryStore) -> None:
    metadata = {
        "speaker": "Alice",
        "source_session_id": "session_1",
        "source_timestamp": "2023-05-08T13:56:00+00:00",
    }
    fact = _make_fact(metadata=metadata)

    await store.upsert(fact)
    retrieved = await store.get(fact.id, "user-1")

    assert retrieved is not None
    assert retrieved.metadata == metadata
    payload = fact.to_qdrant_payload()
    assert payload["metadata"] == metadata


async def test_list_filters_by_speaker_and_session_id(
    store: FakeMemoryStore,
) -> None:
    fact1 = _make_fact(user_id="u1", content="f1", metadata={"speaker": "Alice"}, session_id="s1")
    fact2 = _make_fact(user_id="u1", content="f2", metadata={"speaker": "Bob"}, session_id="s1")
    fact3 = _make_fact(user_id="u1", content="f3", metadata={"speaker": "Alice"}, session_id="s2")
    fact4 = _make_fact(user_id="u2", content="f4", metadata={"speaker": "Alice"}, session_id="s1")

    await store.upsert(fact1)
    await store.upsert(fact2)
    await store.upsert(fact3)
    await store.upsert(fact4)

    # Filter by user_id and speaker
    res_speaker = await store.list(user_id="u1", speaker="Alice")
    assert len(res_speaker) == 2
    assert {f.content for f in res_speaker} == {"f1", "f3"}

    # Filter by user_id, speaker, and session_id
    res_both = await store.list(user_id="u1", speaker="Alice", session_id="s1")
    assert len(res_both) == 1
    assert res_both[0].content == "f1"


async def test_search_scored_returns_actual_configured_scores() -> None:
    """Verify search_scored returns the exact configured similarity scores rather than fake constant 1.0."""
    fact_a = _make_fact(user_id="u1", content="fact A")
    fact_b = _make_fact(user_id="u1", content="fact B")
    custom_scores = {fact_a.id: 0.85, fact_b.id: 0.42}
    store_with_scores = FakeMemoryStore(scores=custom_scores)

    await store_with_scores.upsert(fact_a)
    await store_with_scores.upsert(fact_b)

    scored_results = await store_with_scores.search_scored(
        user_id="u1", query_embedding=[0.1, 0.2]
    )

    assert len(scored_results) == 2
    scored_map = {res.fact.id: res.score for res in scored_results}
    assert scored_map[fact_a.id] == pytest.approx(0.85)
    assert scored_map[fact_b.id] == pytest.approx(0.42)



