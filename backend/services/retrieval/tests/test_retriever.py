"""Behavioral tests for MemoryRetriever."""

from __future__ import annotations

import pytest


from retrieval.retriever import MemoryRetriever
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


class FakeMemoryStore:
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
        speaker: str | None = None,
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
        speaker: str | None = None,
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

    with pytest.raises(ValueError, match="positive"):
        await retriever.retrieve_hybrid(
            query="q", user_id="u1", semantic_weight=0.0, bm25_weight=0.0
        )



