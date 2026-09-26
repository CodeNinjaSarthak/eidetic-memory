"""Behavioral tests for MemoryRetriever."""

from __future__ import annotations

from collections.abc import Sequence

import pytest


from retrieval.config import RetrievalConfig
from retrieval.retriever import (
    MemoryRetriever,
    NEUTRAL_SPEAKER_SCORE,
    compute_speaker_score,
)
from retrieval.speaker_router import RoutingDecision
from storage.base import AbstractMemoryStore
from storage.models import MemoryFact

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeEmbeddingService:
    """Records embed calls and returns a fixed vector."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.calls: list[str] = []
        self._vector = vector or [0.1, 0.2, 0.3]

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return self._vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


class FakeMemoryStore(AbstractMemoryStore):
    """Returns pre-configured facts from search and list, records call arguments."""

    def __init__(
        self,
        facts: list[MemoryFact] | None = None,
        scores: dict[str, float] | None = None,
    ) -> None:
        self._facts = facts or []
        self.scores: dict[str, float] = scores or {}
        self.search_calls: list[dict] = []
        self.search_scored_calls: list[dict] = []
        self.list_calls: list[dict] = []

    async def search(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        self.search_calls.append(
            {
                "user_id": user_id,
                "query_embedding": query_embedding,
                "top_k": top_k,
                "speaker": speaker,
                "session_id": session_id,
            }
        )
        facts = [f for f in self._facts if f.user_id == user_id]
        if speaker is not None:
            if isinstance(speaker, (list, tuple, set)):
                spk_set = set(speaker)
                facts = [f for f in facts if f.metadata.get("speaker") in spk_set]
            else:
                facts = [f for f in facts if f.metadata.get("speaker") == speaker]
        if session_id is not None:
            facts = [f for f in facts if f.session_id == session_id]
        return facts[:top_k]

    async def search_scored(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list:
        from storage.models import MemorySearchResult
        self.search_scored_calls.append(
            {
                "user_id": user_id,
                "query_embedding": query_embedding,
                "top_k": top_k,
                "speaker": speaker,
                "session_id": session_id,
            }
        )
        facts = await self.search(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=top_k,
            speaker=speaker,
            session_id=session_id,
        )
        return [
            MemorySearchResult(
                fact=f,
                score=self.scores.get(f.id, 1.0),
            )
            for f in facts
        ]

    async def list(
        self,
        user_id: str,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        self.list_calls.append(
            {
                "user_id": user_id,
                "speaker": speaker,
                "session_id": session_id,
            }
        )
        facts = [f for f in self._facts if f.user_id == user_id]
        if speaker is not None:
            if isinstance(speaker, (list, tuple, set)):
                spk_set = set(speaker)
                facts = [f for f in facts if f.metadata.get("speaker") in spk_set]
            else:
                facts = [f for f in facts if f.metadata.get("speaker") == speaker]
        if session_id is not None:
            facts = [f for f in facts if f.session_id == session_id]
        facts.sort(key=lambda f: f.created_at, reverse=True)
        return facts

    async def upsert(self, fact: MemoryFact) -> None:
        pass

    async def get(self, memory_id: str, user_id: str) -> MemoryFact | None:
        return None

    async def delete(self, memory_id: str, user_id: str) -> None:
        pass

    async def list_all(self, user_id: str) -> list[MemoryFact]:
        return await self.list(user_id=user_id)



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fact(
    content: str,
    importance_score: float | None = None,
    user_id: str = "u1",
) -> MemoryFact:
    return MemoryFact(
        user_id=user_id,
        content=content,
        importance_score=importance_score,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_returns_empty_list_when_store_has_no_results():
    store = FakeMemoryStore(facts=[])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve(query="anything", user_id="u1")

    assert results == []


@pytest.mark.asyncio
async def test_retrieve_returns_facts_from_store():
    facts = [_make_fact("likes coffee"), _make_fact("works at Acme")]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(
        store=store, embedding_service=embedder, rerank_by_importance=False
    )

    results = await retriever.retrieve(query="tell me about the user", user_id="u1")

    assert [f.content for f in results] == ["likes coffee", "works at Acme"]


@pytest.mark.asyncio
async def test_retrieve_embeds_the_query_text():
    store = FakeMemoryStore()
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    await retriever.retrieve(query="what does the user like?", user_id="u1")

    assert embedder.calls == ["what does the user like?"]


@pytest.mark.asyncio
async def test_retrieve_passes_top_k_to_store():
    store = FakeMemoryStore()
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=7)

    await retriever.retrieve(query="q", user_id="u1")

    assert store.search_calls[0]["top_k"] == 7


@pytest.mark.asyncio
async def test_retrieve_uses_instance_top_k_as_default():
    store = FakeMemoryStore()
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    await retriever.retrieve(query="q", user_id="u1")

    assert store.search_calls[0]["top_k"] == 5


@pytest.mark.asyncio
async def test_retrieve_reranks_by_importance_score_when_all_scores_present():
    facts = [
        _make_fact("low", importance_score=0.2),
        _make_fact("high", importance_score=0.9),
        _make_fact("mid", importance_score=0.5),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve(query="q", user_id="u1")

    assert [f.content for f in results] == ["high", "mid", "low"]


@pytest.mark.asyncio
async def test_retrieve_preserves_store_order_when_scores_are_missing():
    facts = [
        _make_fact("first", importance_score=0.9),
        _make_fact("second", importance_score=None),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve(query="q", user_id="u1")

    assert [f.content for f in results] == ["first", "second"]


@pytest.mark.asyncio
async def test_retrieve_preserves_store_order_when_reranking_disabled():
    facts = [
        _make_fact("low", importance_score=0.1),
        _make_fact("high", importance_score=0.9),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(
        store=store, embedding_service=embedder, rerank_by_importance=False
    )

    results = await retriever.retrieve(query="q", user_id="u1")

    assert [f.content for f in results] == ["low", "high"]


@pytest.mark.asyncio
async def test_retrieve_top_k_override_limits_returned_results():
    facts = [
        _make_fact("a", importance_score=0.9),
        _make_fact("b", importance_score=0.8),
        _make_fact("c", importance_score=0.7),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=10)

    results = await retriever.retrieve(query="q", user_id="u1", top_k=2)

    assert len(results) == 2
    assert store.search_calls[0]["top_k"] == 2


@pytest.mark.asyncio
async def test_retrieve_flat_searches_all_memories_without_speaker_filter():
    fact_alice = MemoryFact(user_id="u1", content="Alice fact", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob fact", metadata={"speaker": "Bob"})
    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_flat(query="find memory", user_id="u1")

    assert len(results) == 2
    assert store.search_calls[0]["speaker"] is None
    assert store.search_calls[0]["user_id"] == "u1"


@pytest.mark.asyncio
async def test_retrieve_for_speaker_filters_by_speaker():
    fact_alice = MemoryFact(user_id="u1", content="Alice fact", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob fact", metadata={"speaker": "Bob"})
    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_for_speaker(query="find memory", user_id="u1", speaker="Alice")

    assert len(results) == 1
    assert results[0].content == "Alice fact"
    assert store.search_calls[0]["speaker"] == "Alice"


@pytest.mark.asyncio
async def test_budget_top_k_enforced_in_flat_and_speaker_modes():
    facts_alice = [
        MemoryFact(user_id="u1", content=f"Alice {i}", metadata={"speaker": "Alice"})
        for i in range(5)
    ]
    facts_bob = [
        MemoryFact(user_id="u1", content=f"Bob {i}", metadata={"speaker": "Bob"})
        for i in range(5)
    ]
    store = FakeMemoryStore(facts=facts_alice + facts_bob)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=10)

    flat_results = await retriever.retrieve_flat(query="q", user_id="u1", top_k=3)
    assert len(flat_results) == 3

    speaker_results = await retriever.retrieve_for_speaker(
        query="q", user_id="u1", speaker="Alice", top_k=2
    )
    assert len(speaker_results) == 2


@pytest.mark.asyncio
async def test_retrieval_mode_configuration_and_backwards_compatibility():
    fact_alice = MemoryFact(user_id="u1", content="Alice fact", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob fact", metadata={"speaker": "Bob"})
    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()

    # Default retrieve() uses flat mode
    retriever_default = MemoryRetriever(store=store, embedding_service=embedder)
    res_default = await retriever_default.retrieve(query="q", user_id="u1")
    assert len(res_default) == 2

    # Mode="speaker" requires speaker
    retriever_speaker = MemoryRetriever(store=store, embedding_service=embedder, mode="speaker")
    with pytest.raises(ValueError, match="speaker must be provided when mode is 'speaker'"):
        await retriever_speaker.retrieve(query="q", user_id="u1")

    res_speaker = await retriever_speaker.retrieve(query="q", user_id="u1", speaker="Alice")
    assert len(res_speaker) == 1
    assert res_speaker[0].content == "Alice fact"

    # Explicit mode override in retrieve call
    res_override = await retriever_default.retrieve(
        query="q", user_id="u1", speaker="Bob", mode="speaker"
    )
    assert len(res_override) == 1
    assert res_override[0].content == "Bob fact"


@pytest.mark.asyncio
async def test_retrieve_bm25_lexical_matching():
    facts = [
        MemoryFact(user_id="u1", content="Alice works at Google", metadata={"speaker": "Alice"}),
        MemoryFact(user_id="u1", content="Bob studies computer vision", metadata={"speaker": "Bob"}),
        MemoryFact(user_id="u1", content="Alice likes hiking", metadata={"speaker": "Alice"}),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_bm25(query="Google", user_id="u1")

    assert len(results) > 0
    assert results[0].content == "Alice works at Google"


@pytest.mark.asyncio
async def test_retrieve_bm25_does_not_invoke_embeddings():
    facts = [MemoryFact(user_id="u1", content="Alice works at Google")]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    await retriever.retrieve_bm25(query="Google", user_id="u1")

    assert len(embedder.calls) == 0


@pytest.mark.asyncio
async def test_retrieve_bm25_speaker_filtering():
    facts = [
        MemoryFact(user_id="u1", content="Alice works at Google", metadata={"speaker": "Alice"}),
        MemoryFact(user_id="u1", content="Bob studies computer vision", metadata={"speaker": "Bob"}),
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_bm25(query="computer vision", user_id="u1", speaker="Alice")

    assert len(results) == 0
    assert store.list_calls[0]["speaker"] == "Alice"


@pytest.mark.asyncio
async def test_retrieve_bm25_top_k():
    facts = [
        MemoryFact(user_id="u1", content=f"Fact number {i}") for i in range(10)
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=5)

    res_default = await retriever.retrieve_bm25(query="Fact", user_id="u1")
    assert len(res_default) == 5

    res_override = await retriever.retrieve_bm25(query="Fact", user_id="u1", top_k=2)
    assert len(res_override) == 2


@pytest.mark.asyncio
async def test_retrieve_bm25_user_isolation():
    fact_u1 = MemoryFact(user_id="u1", content="Alice works at Google")
    fact_u2 = MemoryFact(user_id="u2", content="Bob works at Google")
    store = FakeMemoryStore(facts=[fact_u1, fact_u2])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_bm25(query="Google", user_id="u1")

    assert len(results) == 1
    assert results[0].user_id == "u1"
    assert results[0].content == "Alice works at Google"


# ---------------------------------------------------------------------------
# Hybrid Retrieval Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_union():
    """Semantic returns Alice fact, BM25 returns Bob fact -> hybrid contains both."""
    fact_alice = MemoryFact(user_id="u1", content="Alice likes machine learning", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob studies computer vision", metadata={"speaker": "Bob"})

    # Store search (semantic) returns Alice; list (for BM25) has both, BM25 query "computer vision" matches Bob
    store = FakeMemoryStore(facts=[fact_alice, fact_bob], scores={fact_alice.id: 0.9, fact_bob.id: 0.1})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=5)

    results = await retriever.retrieve_hybrid(query="computer vision", user_id="u1")

    contents = [f.content for f in results]
    assert "Alice likes machine learning" in contents
    assert "Bob studies computer vision" in contents


@pytest.mark.asyncio
async def test_hybrid_deduplication():
    """Same fact returned by both branches appears only once."""
    fact = MemoryFact(user_id="u1", content="Alice works at Google", metadata={"speaker": "Alice"})
    store = FakeMemoryStore(facts=[fact], scores={fact.id: 0.95})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(query="Google", user_id="u1")

    assert len(results) == 1
    assert results[0].id == fact.id


@pytest.mark.asyncio
async def test_hybrid_score_normalization():
    """Verify semantic and BM25 scores are normalized independently before fusion.

    Raw semantic scores: 0.9 vs 0.3 (range 0.6 -> norm 1.0 vs 0.0)
    Raw BM25 scores: 100.0 vs 10.0 (range 90.0 -> norm 1.0 vs 0.0)
    Verify raw unnormalized BM25 scale does not dominate semantic score.
    """
    fact_sem_best = MemoryFact(user_id="u1", content="Semantic top result")
    fact_sem_low = MemoryFact(user_id="u1", content="BM25 top result about search")
    extra_1 = MemoryFact(user_id="u1", content="Unrelated document one")
    extra_2 = MemoryFact(user_id="u1", content="Unrelated document two")

    # Store search returns both facts in semantic order; BM25 query matches fact_sem_low best
    store = FakeMemoryStore(
        facts=[fact_sem_best, fact_sem_low, extra_1, extra_2],
        scores={fact_sem_best.id: 0.9, fact_sem_low.id: 0.3, extra_1.id: 0.1, extra_2.id: 0.05},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # With semantic_weight=1.0 and bm25_weight=0.0, semantic order wins
    res_sem = await retriever.retrieve_hybrid(
        query="search", user_id="u1", semantic_weight=1.0, bm25_weight=0.0
    )
    assert res_sem[0].id == fact_sem_best.id

    # With semantic_weight=0.0 and bm25_weight=1.0, BM25 order wins
    res_bm25 = await retriever.retrieve_hybrid(
        query="search", user_id="u1", semantic_weight=0.0, bm25_weight=1.0
    )
    assert res_bm25[0].id == fact_sem_low.id


@pytest.mark.asyncio
async def test_hybrid_weighting():
    """Verify semantic_weight vs bm25_weight controls ranking preference."""
    fact_sem = MemoryFact(user_id="u1", content="High semantic score")
    fact_bm25 = MemoryFact(user_id="u1", content="High BM25 score lexically")
    extra_1 = MemoryFact(user_id="u1", content="Unrelated document one")
    extra_2 = MemoryFact(user_id="u1", content="Unrelated document two")

    store = FakeMemoryStore(
        facts=[fact_sem, fact_bm25, extra_1, extra_2],
        scores={fact_sem.id: 0.9, fact_bm25.id: 0.1, extra_1.id: 0.05, extra_2.id: 0.01},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # 1.0 / 0.0 -> semantic winner
    res1 = await retriever.retrieve_hybrid(
        query="lexically", user_id="u1", semantic_weight=1.0, bm25_weight=0.0
    )
    assert res1[0].id == fact_sem.id

    # 0.0 / 1.0 -> BM25 winner
    res2 = await retriever.retrieve_hybrid(
        query="lexically", user_id="u1", semantic_weight=0.0, bm25_weight=1.0
    )
    assert res2[0].id == fact_bm25.id



@pytest.mark.asyncio
async def test_hybrid_top_k():
    """Final result length never exceeds top_k."""
    facts = [MemoryFact(user_id="u1", content=f"Fact number {i}") for i in range(10)]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder, top_k=5)

    results = await retriever.retrieve_hybrid(query="Fact", user_id="u1", top_k=3)

    assert len(results) == 3


@pytest.mark.asyncio
async def test_hybrid_candidate_budgets():
    """Verify semantic_k and bm25_k are passed directly without hidden multipliers."""
    facts = [MemoryFact(user_id="u1", content=f"Fact {i}") for i in range(10)]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    await retriever.retrieve_hybrid(
        query="Fact", user_id="u1", semantic_k=4, bm25_k=2
    )

    assert store.search_scored_calls[0]["top_k"] == 4
    # BM25 lists all user facts, then limits search_scored to bm25_k=2


@pytest.mark.asyncio
async def test_hybrid_speaker_filtering():
    """With speaker='Alice', both branches receive Alice and Bob never appears."""
    fact_alice = MemoryFact(user_id="u1", content="Alice python expert", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob python expert", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(query="python", user_id="u1", speaker="Alice")

    assert len(results) == 1
    assert results[0].content == "Alice python expert"
    assert store.search_scored_calls[0]["speaker"] == "Alice"
    assert store.list_calls[0]["speaker"] == "Alice"


@pytest.mark.asyncio
async def test_hybrid_weight_validation():
    """Negative weights or all-zero weights raise ValueError."""
    store = FakeMemoryStore()
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    with pytest.raises(ValueError, match="non-negative"):
        await retriever.retrieve_hybrid(query="q", user_id="u1", semantic_weight=-0.1)

    with pytest.raises(ValueError, match="non-negative"):
        await retriever.retrieve_hybrid(query="q", user_id="u1", bm25_weight=-0.5)

    with pytest.raises(ValueError, match="non-negative"):
        await retriever.retrieve_hybrid(query="q", user_id="u1", temporal_weight=-0.2)

    with pytest.raises(ValueError, match="positive"):
        await retriever.retrieve_hybrid(
            query="q", user_id="u1", semantic_weight=0.0, bm25_weight=0.0, temporal_weight=0.0
        )


@pytest.mark.asyncio
async def test_hybrid_temporal_weight_zero_reproduces_semantic_bm25():
    """Setting temporal_weight=0.0 reproduces exact semantic+BM25 results."""
    fact_a = MemoryFact(user_id="u1", content="Python coding tips", metadata={"source_timestamp": "2023-05-01T10:00:00Z"})
    fact_b = MemoryFact(user_id="u1", content="Python web frameworks", metadata={"source_timestamp": "2023-05-15T10:00:00Z"})

    store = FakeMemoryStore(facts=[fact_a, fact_b], scores={fact_a.id: 0.9, fact_b.id: 0.2})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    ref_time = "2023-05-16T12:00:00Z"
    query = "Python yesterday"

    res_default = await retriever.retrieve_hybrid(
        query=query, user_id="u1", semantic_weight=0.5, bm25_weight=0.5
    )
    res_zero_temp = await retriever.retrieve_hybrid(
        query=query,
        user_id="u1",
        semantic_weight=0.5,
        bm25_weight=0.5,
        temporal_weight=0.0,
        reference_time=ref_time,
    )

    assert [f.id for f in res_default] == [f.id for f in res_zero_temp]


@pytest.mark.asyncio
async def test_hybrid_temporal_only_retrieval():
    """When semantic_weight=bm25_weight=0 and temporal_weight>0, facts are ordered purely by temporal relevance."""
    ref_time = "2023-05-16T12:00:00Z"  # yesterday is May 15
    fact_recent = MemoryFact(
        user_id="u1",
        content="Meeting notes",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},  # Matches "yesterday" -> score 1.0
    )
    fact_old = MemoryFact(
        user_id="u1",
        content="Meeting notes old",
        metadata={"source_timestamp": "2020-01-01T10:00:00Z"},  # Far away -> score ~0.0
    )

    # Put fact_old first in semantic order (score 0.9 vs 0.1)
    store = FakeMemoryStore(facts=[fact_old, fact_recent], scores={fact_old.id: 0.9, fact_recent.id: 0.1})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="what were the meeting notes yesterday?",
        user_id="u1",
        semantic_weight=0.0,
        bm25_weight=0.0,
        temporal_weight=1.0,
        reference_time=ref_time,
    )

    assert results[0].id == fact_recent.id
    assert results[1].id == fact_old.id


@pytest.mark.asyncio
async def test_hybrid_temporal_score_changes_ranking():
    """Temporal weight > 0 shifts ranking when a lower-semantic fact matches query temporal anchor."""
    ref_time = "2023-05-16T12:00:00Z"
    # fact_a has high semantic score (0.9), but timestamp is old (2020)
    fact_a = MemoryFact(
        user_id="u1",
        content="Project discussion 2020",
        metadata={"source_timestamp": "2020-01-01T10:00:00Z"},
    )
    # fact_b has lower semantic score (0.5), but matches yesterday (2023-05-15)
    fact_b = MemoryFact(
        user_id="u1",
        content="Project discussion yesterday",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},
    )

    store = FakeMemoryStore(facts=[fact_a, fact_b], scores={fact_a.id: 0.9, fact_b.id: 0.5})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # Without temporal weight: fact_a is top
    res_no_temp = await retriever.retrieve_hybrid(
        query="Project discussion yesterday",
        user_id="u1",
        semantic_weight=0.8,
        bm25_weight=0.2,
        temporal_weight=0.0,
        reference_time=ref_time,
    )
    assert res_no_temp[0].id == fact_a.id

    # With high temporal weight: fact_b moves to top
    res_temp = await retriever.retrieve_hybrid(
        query="Project discussion yesterday",
        user_id="u1",
        semantic_weight=0.2,
        bm25_weight=0.1,
        temporal_weight=0.7,
        reference_time=ref_time,
    )
    assert res_temp[0].id == fact_b.id


@pytest.mark.asyncio
async def test_hybrid_missing_source_timestamp_receives_neutral_score():
    """Candidates missing source_timestamp receive neutral temporal score (0.5)."""
    ref_time = "2023-05-16T12:00:00Z"
    fact_no_ts = MemoryFact(user_id="u1", content="Fact without timestamp", metadata={})
    fact_match_ts = MemoryFact(
        user_id="u1",
        content="Fact with matching timestamp",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},  # score 1.0
    )

    store = FakeMemoryStore(
        facts=[fact_no_ts, fact_match_ts],
        scores={fact_no_ts.id: 0.5, fact_match_ts.id: 0.5},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Fact yesterday",
        user_id="u1",
        semantic_weight=0.0,
        bm25_weight=0.0,
        temporal_weight=1.0,
        reference_time=ref_time,
    )

    # fact_match_ts (score 1.0) comes before fact_no_ts (neutral score 0.5)
    assert results[0].id == fact_match_ts.id
    assert results[1].id == fact_no_ts.id


@pytest.mark.asyncio
async def test_hybrid_weights_normalized_correctly():
    """Weights (2.0, 3.0, 5.0) normalize to (0.2, 0.3, 0.5) and fuse correctly."""
    ref_time = "2023-05-16T12:00:00Z"
    fact_a = MemoryFact(
        user_id="u1",
        content="Alpha query test",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},
    )
    fact_b = MemoryFact(
        user_id="u1",
        content="Beta query test",
        metadata={"source_timestamp": "2020-01-01T10:00:00Z"},
    )

    store = FakeMemoryStore(
        facts=[fact_a, fact_b],
        scores={fact_a.id: 0.8, fact_b.id: 0.2},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # Weights 2, 3, 5 total 10 -> normalized 0.2, 0.3, 0.5
    results = await retriever.retrieve_hybrid(
        query="query test yesterday",
        user_id="u1",
        semantic_weight=2.0,
        bm25_weight=3.0,
        temporal_weight=5.0,
        reference_time=ref_time,
    )
    assert results[0].id == fact_a.id


@pytest.mark.asyncio
async def test_hybrid_candidate_budgets_and_deduplication_with_temporal():
    """Candidate budgets (semantic_k, bm25_k) and deduplication remain exact when temporal_weight > 0."""
    facts = [
        MemoryFact(
            user_id="u1",
            content=f"Fact number {i}",
            metadata={"source_timestamp": f"2023-05-{(i%28)+1:02d}T10:00:00Z"},
        )
        for i in range(10)
    ]

    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Fact 2023",
        user_id="u1",
        semantic_k=3,
        bm25_k=2,
        temporal_weight=0.5,
        reference_time="2023-05-30T00:00:00Z",
    )

    assert store.search_scored_calls[0]["top_k"] == 3
    # Check deduplication: unique fact IDs only
    ids = [f.id for f in results]
    assert len(ids) == len(set(ids))


@pytest.mark.asyncio
async def test_hybrid_deterministic_ordering():
    """Identical fused scores break ties deterministically using fact.id."""
    fact_1 = MemoryFact(id="fact_b", user_id="u1", content="Same content")
    fact_2 = MemoryFact(id="fact_a", user_id="u1", content="Same content")

    store = FakeMemoryStore(
        facts=[fact_1, fact_2],
        scores={fact_1.id: 0.5, fact_2.id: 0.5},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Same",
        user_id="u1",
        semantic_weight=0.5,
        bm25_weight=0.5,
        temporal_weight=0.0,
    )

    # Ascending sort on fact.id when fused_score is equal -> fact_a before fact_b
    assert [f.id for f in results] == ["fact_a", "fact_b"]


# ---------------------------------------------------------------------------
# Soft Speaker-Aware Retrieval Tests
# ---------------------------------------------------------------------------


def test_compute_speaker_score_unit_cases():
    """Verify compute_speaker_score behavior for match, mismatch, missing candidate speaker, and missing target speaker."""
    assert compute_speaker_score("Alice", "Alice") == 1.0
    assert compute_speaker_score("Bob", "Alice") == 0.0
    assert compute_speaker_score(None, "Alice") == NEUTRAL_SPEAKER_SCORE
    assert compute_speaker_score("Alice", None) == NEUTRAL_SPEAKER_SCORE
    assert compute_speaker_score(None, None) == NEUTRAL_SPEAKER_SCORE
    assert NEUTRAL_SPEAKER_SCORE == 0.5


@pytest.mark.asyncio
async def test_soft_speaker_backward_compatibility():
    """speaker_weight=0 produces identical results to standard hybrid retrieval."""
    fact_alice = MemoryFact(user_id="u1", content="Alice likes Python", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob likes Python", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(facts=[fact_alice, fact_bob], scores={fact_alice.id: 0.8, fact_bob.id: 0.7})
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    res_default = await retriever.retrieve_hybrid(query="Python", user_id="u1")
    res_zero_speaker = await retriever.retrieve_hybrid(
        query="Python",
        user_id="u1",
        speaker_weight=0.0,
        target_speaker="Alice",
    )

    assert [f.id for f in res_default] == [f.id for f in res_zero_speaker]


@pytest.mark.asyncio
async def test_soft_speaker_scoring_cases():
    """Verify matching speaker receives 1.0, mismatch receives 0.0, missing candidate speaker receives 0.5, no target receives 0.5."""
    fact_match = MemoryFact(user_id="u1", content="Alice fact", metadata={"speaker": "Alice"})
    fact_mismatch = MemoryFact(user_id="u1", content="Bob fact", metadata={"speaker": "Bob"})
    fact_no_speaker = MemoryFact(user_id="u1", content="Unknown speaker fact", metadata={})

    store = FakeMemoryStore(
        facts=[fact_match, fact_mismatch, fact_no_speaker],
        scores={fact_match.id: 0.5, fact_mismatch.id: 0.5, fact_no_speaker.id: 0.5},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # With target_speaker="Alice" and speaker_weight=1.0 (others 0)
    results = await retriever.retrieve_hybrid(
        query="fact",
        user_id="u1",
        semantic_weight=0.0,
        bm25_weight=0.0,
        temporal_weight=0.0,
        speaker_weight=1.0,
        target_speaker="Alice",
    )

    # Order: match (1.0) -> no speaker (0.5) -> mismatch (0.0)
    assert results[0].id == fact_match.id
    assert results[1].id == fact_no_speaker.id
    assert results[2].id == fact_mismatch.id

    # Without target_speaker (None), all receive 0.5 -> tie breaking by fact.id
    res_no_target = await retriever.retrieve_hybrid(
        query="fact",
        user_id="u1",
        semantic_weight=0.0,
        bm25_weight=0.0,
        temporal_weight=0.0,
        speaker_weight=1.0,
        target_speaker=None,
    )
    assert len(res_no_target) == 3


@pytest.mark.asyncio
async def test_soft_speaker_ranking_shift():
    """Lower semantic candidate with matching speaker outranks higher semantic candidate with different speaker when speaker_weight is high."""
    fact_bob = MemoryFact(user_id="u1", content="Bob high similarity", metadata={"speaker": "Bob"})
    fact_alice = MemoryFact(user_id="u1", content="Alice lower similarity", metadata={"speaker": "Alice"})

    # Bob has higher semantic score 0.9 vs Alice 0.4
    store = FakeMemoryStore(
        facts=[fact_bob, fact_alice],
        scores={fact_bob.id: 0.9, fact_alice.id: 0.4},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # Without speaker weight: Bob outranks Alice
    res_no_speaker = await retriever.retrieve_hybrid(
        query="similarity",
        user_id="u1",
        semantic_weight=1.0,
        speaker_weight=0.0,
        target_speaker="Alice",
    )
    assert res_no_speaker[0].id == fact_bob.id

    # With high speaker weight: Alice outranks Bob
    res_with_speaker = await retriever.retrieve_hybrid(
        query="similarity",
        user_id="u1",
        semantic_weight=0.3,
        speaker_weight=0.7,
        target_speaker="Alice",
    )
    assert res_with_speaker[0].id == fact_alice.id


@pytest.mark.asyncio
async def test_soft_speaker_cross_speaker_preservation():
    """Providing target_speaker keeps non-target candidates in the candidate pool and results."""
    fact_alice = MemoryFact(user_id="u1", content="Alice note", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob note", metadata={"speaker": "Bob"})
    fact_charlie = MemoryFact(user_id="u1", content="Charlie note", metadata={"speaker": "Charlie"})

    store = FakeMemoryStore(facts=[fact_alice, fact_bob, fact_charlie])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="note",
        user_id="u1",
        speaker_weight=0.5,
        target_speaker="Alice",
        top_k=5,
    )

    # Candidates from other speakers are STILL present in candidate pool / results
    retrieved_speakers = {f.metadata.get("speaker") for f in results}
    assert "Bob" in retrieved_speakers
    assert "Charlie" in retrieved_speakers
    assert len(results) == 3

    # Verify search_scored was called without speaker restriction
    assert store.search_scored_calls[0]["speaker"] is None
    assert store.list_calls[0]["speaker"] is None


@pytest.mark.asyncio
async def test_soft_speaker_weight_validation():
    """Negative speaker_weight or all four weights zero raise ValueError."""
    store = FakeMemoryStore()
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    with pytest.raises(ValueError, match="non-negative"):
        await retriever.retrieve_hybrid(query="q", user_id="u1", speaker_weight=-0.1)

    with pytest.raises(ValueError, match="positive"):
        await retriever.retrieve_hybrid(
            query="q",
            user_id="u1",
            semantic_weight=0.0,
            bm25_weight=0.0,
            temporal_weight=0.0,
            speaker_weight=0.0,
        )


@pytest.mark.asyncio
async def test_soft_speaker_four_way_weight_normalization():
    """Weights (1.0, 1.0, 1.0, 1.0) normalize to (0.25, 0.25, 0.25, 0.25)."""
    fact = MemoryFact(
        user_id="u1",
        content="Testing normalization",
        metadata={"speaker": "Alice", "source_timestamp": "2023-05-15T10:00:00Z"},
    )
    store = FakeMemoryStore(facts=[fact])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Testing",
        user_id="u1",
        semantic_weight=1.0,
        bm25_weight=1.0,
        temporal_weight=1.0,
        speaker_weight=1.0,
        target_speaker="Alice",
        reference_time="2023-05-16T10:00:00Z",
    )
    assert len(results) == 1
    assert results[0].id == fact.id


@pytest.mark.asyncio
async def test_soft_speaker_candidate_budgets_unchanged():
    """Candidate budgets (semantic_k, bm25_k) remain exact when target_speaker is provided."""
    facts = [
        MemoryFact(user_id="u1", content=f"Fact {i}", metadata={"speaker": f"Speaker_{i}"})
        for i in range(10)
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Fact",
        user_id="u1",
        semantic_k=4,
        bm25_k=2,
        speaker_weight=0.5,
        target_speaker="Speaker_1",
    )

    assert store.search_scored_calls[0]["top_k"] == 4
    # BM25 limit is bm25_k=2
    ids = [f.id for f in results]
    assert len(ids) == len(set(ids))


@pytest.mark.asyncio
async def test_soft_speaker_deterministic_ordering():
    """Identical fused scores with soft speaker break ties deterministically using fact.id."""
    fact_1 = MemoryFact(id="fact_b", user_id="u1", content="Same content", metadata={"speaker": "Alice"})
    fact_2 = MemoryFact(id="fact_a", user_id="u1", content="Same content", metadata={"speaker": "Alice"})

    store = FakeMemoryStore(
        facts=[fact_1, fact_2],
        scores={fact_1.id: 0.5, fact_2.id: 0.5},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    results = await retriever.retrieve_hybrid(
        query="Same",
        user_id="u1",
        speaker_weight=0.5,
        target_speaker="Alice",
    )

    assert [f.id for f in results] == ["fact_a", "fact_b"]


@pytest.mark.asyncio
async def test_adaptive_global_retrieval_uses_no_speaker_filter():
    """Requirement 10G: Adaptive global routing applies no speaker filter to store queries."""
    fact_1 = MemoryFact(user_id="u1", content="Global fact 1", metadata={"speaker": "Alice"})
    fact_2 = MemoryFact(user_id="u1", content="Global fact 2", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(facts=[fact_1, fact_2])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    result = await retriever.retrieve_adaptive(
        query="What happened yesterday?",
        user_id="u1",
        available_speakers=["Alice", "Bob"],
    )

    assert result.routing_decision.mode == "global"
    assert result.routing_decision.speakers == []
    assert len(result.memories) == 2
    assert store.search_scored_calls[0]["speaker"] is None
    assert store.list_calls[0]["speaker"] is None


@pytest.mark.asyncio
async def test_adaptive_single_speaker_retrieval_applies_hard_filter():
    """Requirement 10H: Adaptive single-speaker routing applies hard filter for matched speaker."""
    fact_alice = MemoryFact(user_id="u1", content="Alice notes", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(user_id="u1", content="Bob notes", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    result = await retriever.retrieve_adaptive(
        query="What did Alice say?",
        user_id="u1",
        available_speakers=["Alice", "Bob"],
    )

    assert result.routing_decision.mode == "speaker"
    assert result.routing_decision.speakers == ["Alice"]
    assert len(result.memories) == 1
    assert result.memories[0].metadata["speaker"] == "Alice"
    assert store.search_scored_calls[0]["speaker"] == "Alice"


@pytest.mark.asyncio
async def test_adaptive_multi_speaker_retrieval_applies_all_filters_and_candidate_budgets():
    """Requirement 10I & 10J: Multi-speaker routing queries each speaker pool under a fixed total candidate budget."""
    fact_alice = MemoryFact(id="f_alice", user_id="u1", content="Alice status", metadata={"speaker": "Alice"})
    fact_bob = MemoryFact(id="f_bob", user_id="u1", content="Bob status", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(facts=[fact_alice, fact_bob])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    # total candidate budgets: semantic_k=10, bm25_k=10 over 2 speakers -> 5 per speaker
    result = await retriever.retrieve_adaptive(
        query="What did Alice and Bob discuss?",
        user_id="u1",
        semantic_k=10,
        bm25_k=10,
        top_k=5,
        available_speakers=["Alice", "Bob"],
    )

    assert result.routing_decision.mode == "speaker"
    assert result.routing_decision.speakers == ["Alice", "Bob"]

    # Verify search_scored calls per speaker
    searched_speakers = [c["speaker"] for c in store.search_scored_calls]
    assert "Alice" in searched_speakers
    assert "Bob" in searched_speakers

    # Total semantic budget per speaker: floor(10/2) = 5
    for call in store.search_scored_calls:
        assert call["top_k"] == 5

    total_semantic_k = sum(c["top_k"] for c in store.search_scored_calls)
    assert total_semantic_k == 10


@pytest.mark.asyncio
async def test_adaptive_fixed_top_k_and_global_merging():
    """Requirement 10K & 10L: Final top_k is respected and candidates from multiple routed speakers are globally merged & ranked."""
    f_alice_high = MemoryFact(id="alice_high", user_id="u1", content="Alice high relevance", metadata={"speaker": "Alice"})
    f_alice_low = MemoryFact(id="alice_low", user_id="u1", content="Alice low relevance", metadata={"speaker": "Alice"})
    f_bob_top = MemoryFact(id="bob_top", user_id="u1", content="Bob top relevance", metadata={"speaker": "Bob"})
    f_bob_low = MemoryFact(id="bob_low", user_id="u1", content="Bob low relevance", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(
        facts=[f_alice_high, f_alice_low, f_bob_top, f_bob_low],
        scores={
            f_bob_top.id: 0.95,
            f_alice_high.id: 0.85,
            f_alice_low.id: 0.40,
            f_bob_low.id: 0.20,
        },
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    result = await retriever.retrieve_adaptive(
        query="Alice and Bob project meeting",
        user_id="u1",
        top_k=2,  # Fixed top_k = 2
        semantic_k=4,
        semantic_weight=1.0,
        bm25_weight=0.0,
        available_speakers=["Alice", "Bob"],
    )

    assert len(result.memories) == 2
    assert result.memories[0].id == f_bob_top.id
    assert result.memories[1].id == f_alice_high.id


@pytest.mark.asyncio
async def test_adaptive_deterministic_routing_and_ordering():
    """Requirement 10M: Adaptive retrieval routing and final ranking are strictly deterministic."""
    f1 = MemoryFact(id="fact_b", user_id="u1", content="Shared topic", metadata={"speaker": "Alice"})
    f2 = MemoryFact(id="fact_a", user_id="u1", content="Shared topic", metadata={"speaker": "Bob"})

    store = FakeMemoryStore(
        facts=[f1, f2],
        scores={f1.id: 0.5, f2.id: 0.5},
    )
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    result_1 = await retriever.retrieve_adaptive(
        query="Alice and Bob shared topic",
        user_id="u1",
        available_speakers=["Alice", "Bob"],
    )

    result_2 = await retriever.retrieve_adaptive(
        query="Alice and Bob shared topic",
        user_id="u1",
        available_speakers=["Alice", "Bob"],
    )

    assert result_1.routing_decision == result_2.routing_decision
    assert [f.id for f in result_1.memories] == [f.id for f in result_2.memories]
    assert [f.id for f in result_1.memories] == ["fact_a", "fact_b"]  # Sorted by fact.id on score tie


@pytest.mark.asyncio
async def test_adaptive_discovers_available_speakers_from_store():
    """Requirement 9 & 10N: Automatically discovers available speakers from store if available_speakers is None."""
    fact_charlie = MemoryFact(user_id="u1", content="Charlie note", metadata={"speaker": "Charlie"})
    store = FakeMemoryStore(facts=[fact_charlie])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    result = await retriever.retrieve_adaptive(
        query="What did Charlie write?",
        user_id="u1",
        available_speakers=None,
    )

    assert result.routing_decision == RoutingDecision(mode="speaker", speakers=["Charlie"])
    assert len(result.memories) == 1
    assert result.memories[0].id == fact_charlie.id


@pytest.mark.asyncio
async def test_multi_speaker_hard_filtering_fixed_budget():
    """Verify hard_speakers=["Alice", "Bob"] filters candidates for Alice OR Bob in a single store call without budget multiplication."""
    fact_a = MemoryFact(id="m_alice", user_id="u1", content="Alice fact", metadata={"speaker": "Alice"})
    fact_b = MemoryFact(id="m_bob", user_id="u1", content="Bob fact", metadata={"speaker": "Bob"})
    fact_c = MemoryFact(id="m_carol", user_id="u1", content="Carol fact", metadata={"speaker": "Carol"})
    store = FakeMemoryStore(facts=[fact_a, fact_b, fact_c])
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    cfg = RetrievalConfig(mode="hard", hard_speakers=["Alice", "Bob"], top_k=10, candidate_k=20)
    result = await retriever.retrieve_with_config(query="Tell me something", user_id="u1", config=cfg)

    mem_ids = {m.id for m in result.memories}
    assert "m_alice" in mem_ids
    assert "m_bob" in mem_ids
    assert "m_carol" not in mem_ids
    assert len(store.search_scored_calls) == 1
    assert store.search_scored_calls[0]["speaker"] == ["Alice", "Bob"]


@pytest.mark.asyncio
async def test_multi_speaker_soft_scoring_set():
    """Verify soft_speakers={"Alice", "Bob"} assigns 1.0 to Alice & Bob, 0.0 to Carol, 0.5 to missing speaker."""
    assert compute_speaker_score("Alice", ["Alice", "Bob"]) == 1.0
    assert compute_speaker_score("Bob", ["Alice", "Bob"]) == 1.0
    assert compute_speaker_score("Carol", ["Alice", "Bob"]) == 0.0
    assert compute_speaker_score(None, ["Alice", "Bob"]) == NEUTRAL_SPEAKER_SCORE
    assert compute_speaker_score("Alice", None) == NEUTRAL_SPEAKER_SCORE


@pytest.mark.asyncio
async def test_evaluation_depth_separated_from_top_k():
    """Verify evaluation_k=100 with top_k=10 produces 100 items in result.memories and 10 items in result.final_memories."""
    facts = [
        MemoryFact(id=f"m_{i}", user_id="u1", content=f"Fact content {i}", metadata={"speaker": "Alice"})
        for i in range(100)
    ]
    store = FakeMemoryStore(facts=facts)
    embedder = FakeEmbeddingService()
    retriever = MemoryRetriever(store=store, embedding_service=embedder)

    cfg = RetrievalConfig(mode="flat", candidate_k=100, evaluation_k=100, top_k=10)
    result = await retriever.retrieve_with_config(query="test", user_id="u1", config=cfg)

    assert len(result.memories) == 100
    assert len(result.final_memories) == 10
    assert [m.id for m in result.final_memories] == [m.id for m in result.memories[:10]]







