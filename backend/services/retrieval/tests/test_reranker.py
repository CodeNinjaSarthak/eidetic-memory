"""Comprehensive unit and integration tests for standalone cross-encoder reranker, unified config, and result metadata."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest

from retrieval.config import RetrievalConfig, RetrievalResult
from retrieval.reranker import AbstractReranker, CrossEncoderReranker
from retrieval.retriever import MemoryRetriever
from storage.base import AbstractMemoryStore
from storage.models import MemoryFact, MemorySearchResult


class FakeEmbeddingService:
    """Fake embedding service returning dummy vector."""

    async def embed(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeMemoryStore(AbstractMemoryStore):
    """Fake memory store with in-memory facts and controllable search scores."""

    def __init__(
        self,
        facts: list[MemoryFact] | None = None,
        scores: dict[str, float] | None = None,
        speakers: list[str] | None = None,
    ) -> None:
        self._facts = facts or []
        self.scores = scores or {}
        self.speakers = speakers or ["Alice", "Bob"]
        self.search_scored_calls: list[dict] = []

    async def add(self, fact: MemoryFact) -> None:
        self._facts.append(fact)

    async def upsert(self, fact: MemoryFact) -> None:
        self._facts.append(fact)

    async def list_all(self, limit: int = 100) -> list[MemoryFact]:
        return self._facts[:limit]

    async def get(self, memory_id: str) -> MemoryFact | None:
        for f in self._facts:
            if f.id == memory_id:
                return f
        return None

    async def delete(self, memory_id: str) -> bool:
        return True

    async def search(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        results = await self.search_scored(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=top_k,
            speaker=speaker,
            session_id=session_id,
        )
        return [r.fact for r in results]

    async def search_scored(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        self.search_scored_calls.append(
            {"user_id": user_id, "top_k": top_k, "speaker": speaker}
        )
        filtered = self._facts
        if speaker is not None:
            filtered = [
                f
                for f in self._facts
                if isinstance(f.metadata, dict) and f.metadata.get("speaker") == speaker
            ]
        results = []
        for f in filtered:
            score = self.scores.get(f.id, 0.8)
            results.append(MemorySearchResult(fact=f, score=score))
        return results[:top_k]

    async def list(
        self,
        user_id: str,
        speaker: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        if speaker is not None:
            return [
                f
                for f in self._facts
                if isinstance(f.metadata, dict) and f.metadata.get("speaker") == speaker
            ]
        return self._facts

    async def list_speakers(self, user_id: str) -> list[str]:
        return self.speakers


class FakeReranker(AbstractReranker):
    """Fake reranker recording calls and returning preset scores."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.calls: list[dict] = []

    async def rerank_scored(
        self,
        query: str,
        candidates: list[MemoryFact],
        top_k: int,
    ) -> list[tuple[MemoryFact, float]]:
        self.calls.append(
            {"query": query, "candidates": candidates, "top_k": top_k}
        )
        scored = []
        for c in candidates:
            score = self.scores.get(c.id, 0.5)
            scored.append((c, score))
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Unit Tests for Reranker Abstraction & Class
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reranker_correct_query_document_pairs() -> None:
    """Test 1: Verify correct query-document pairs are passed to CrossEncoder."""
    reranker = CrossEncoderReranker(model_name="test-model")
    reranker._model = MagicMock()
    reranker._is_loaded = True
    reranker._model.predict.return_value = [0.9, 0.1]

    facts = [
        MemoryFact(id="f1", content="Python memory", user_id="u1"),
        MemoryFact(id="f2", content="Vector store", user_id="u1"),
    ]

    res = await reranker.rerank("Search query", facts, top_k=2)

    assert len(res) == 2
    reranker._model.predict.assert_called_once_with(
        [["Search query", "Python memory"], ["Search query", "Vector store"]],
        batch_size=32,
    )


@pytest.mark.asyncio
async def test_reranker_top_k_respected() -> None:
    """Test 2: top_k is respected by the reranker."""
    fake_reranker = FakeReranker(scores={"f1": 0.9, "f2": 0.8, "f3": 0.7})
    facts = [
        MemoryFact(id="f1", content="c1", user_id="u1"),
        MemoryFact(id="f2", content="c2", user_id="u1"),
        MemoryFact(id="f3", content="c3", user_id="u1"),
    ]

    res = await fake_reranker.rerank("query", facts, top_k=2)
    assert len(res) == 2
    assert [f.id for f in res] == ["f1", "f2"]


@pytest.mark.asyncio
async def test_reranker_candidate_k_respected() -> None:
    """Test 3: candidate_k candidate pool entering reranker is respected."""
    facts = [
        MemoryFact(id=f"f{i}", content=f"content {i}", user_id="u1")
        for i in range(10)
    ]
    store = FakeMemoryStore(facts=facts)
    embedding_service = FakeEmbeddingService()
    fake_reranker = FakeReranker()

    retriever = MemoryRetriever(
        store=store, embedding_service=embedding_service, reranker=fake_reranker
    )

    res = await retriever.retrieve_hybrid(
        query="test",
        user_id="u1",
        top_k=2,
        candidate_k=5,
        use_reranker=True,
    )

    assert len(res) == 2
    assert len(fake_reranker.calls) == 1
    # Check candidates entering reranker is candidate_k (5)
    candidates_seen = fake_reranker.calls[0]["candidates"]
    assert len(candidates_seen) == 5


@pytest.mark.asyncio
async def test_reranker_fewer_candidates_than_candidate_k() -> None:
    """Test 4: Fewer candidates available than candidate_k works gracefully."""
    facts = [
        MemoryFact(id="f1", content="c1", user_id="u1"),
        MemoryFact(id="f2", content="c2", user_id="u1"),
    ]
    store = FakeMemoryStore(facts=facts)
    embedding_service = FakeEmbeddingService()
    fake_reranker = FakeReranker()

    retriever = MemoryRetriever(
        store=store, embedding_service=embedding_service, reranker=fake_reranker
    )

    res = await retriever.retrieve_hybrid(
        query="test",
        user_id="u1",
        top_k=5,
        candidate_k=10,
        use_reranker=True,
    )

    assert len(res) == 2
    assert len(fake_reranker.calls[0]["candidates"]) == 2


@pytest.mark.asyncio
async def test_reranker_deterministic_tie_handling() -> None:
    """Test 5: Deterministic tie handling using fact.id ascending when rerank scores equal."""
    fake_reranker = FakeReranker(scores={"f_b": 0.5, "f_a": 0.5, "f_c": 0.5})
    facts = [
        MemoryFact(id="f_b", content="c1", user_id="u1"),
        MemoryFact(id="f_a", content="c2", user_id="u1"),
        MemoryFact(id="f_c", content="c3", user_id="u1"),
    ]

    res = await fake_reranker.rerank("query", facts, top_k=3)
    assert [f.id for f in res] == ["f_a", "f_b", "f_c"]


@pytest.mark.asyncio
async def test_reranker_scores_separate_from_retrieval_scores() -> None:
    """Test 6: Reranker scores remain separate from pre-rerank retrieval scores in RetrievalResult."""
    facts = [
        MemoryFact(id="f1", content="apple", user_id="u1"),
        MemoryFact(id="f2", content="banana", user_id="u1"),
    ]
    store = FakeMemoryStore(facts=facts, scores={"f1": 0.9, "f2": 0.4})
    fake_reranker = FakeReranker(scores={"f1": 0.1, "f2": 0.95})

    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    config = RetrievalConfig(
        mode="flat", top_k=2, use_reranker=True, reranker=fake_reranker
    )
    result: RetrievalResult = await retriever.retrieve_with_config(
        query="fruit", user_id="u1", config=config
    )

    assert result.reranked is True
    assert result.pre_rerank_scores is not None
    assert result.reranker_scores is not None
    assert result.pre_rerank_scores["f1"] > result.pre_rerank_scores["f2"]
    assert result.reranker_scores["f2"] > result.reranker_scores["f1"]


def test_model_not_loaded_unless_requested() -> None:
    """Test 7: CrossEncoderReranker is not loaded at instantiation time."""
    reranker = CrossEncoderReranker(model_name="dummy-model")
    assert reranker.is_loaded is False


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_existing_retrieve_hybrid_unchanged_when_reranker_disabled() -> None:
    """Test 8: Existing retrieve_hybrid behavior is unchanged when reranker is disabled."""
    facts = [
        MemoryFact(id="f1", content="apple", user_id="u1"),
        MemoryFact(id="f2", content="banana", user_id="u1"),
    ]
    store = FakeMemoryStore(facts=facts, scores={"f1": 0.9, "f2": 0.4})
    retriever = MemoryRetriever(
        store=store, embedding_service=FakeEmbeddingService()
    )

    res = await retriever.retrieve_hybrid(
        query="fruit", user_id="u1", top_k=2, use_reranker=False
    )
    assert [f.id for f in res] == ["f1", "f2"]


@pytest.mark.asyncio
async def test_retrieve_adaptive_can_use_reranking() -> None:
    """Test 9: retrieve_adaptive works with reranking."""
    facts = [
        MemoryFact(
            id="f1", content="c1", user_id="u1", metadata={"speaker": "Alice"}
        ),
        MemoryFact(
            id="f2", content="c2", user_id="u1", metadata={"speaker": "Alice"}
        ),
    ]
    store = FakeMemoryStore(facts=facts, speakers=["Alice"])
    fake_reranker = FakeReranker(scores={"f1": 0.2, "f2": 0.9})
    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    res = await retriever.retrieve_adaptive(
        query="Alice query",
        user_id="u1",
        top_k=2,
        use_reranker=True,
    )

    assert [f.id for f in res.memories] == ["f2", "f1"]
    assert res.routing_decision.mode == "speaker"


@pytest.mark.asyncio
async def test_multi_speaker_candidates_merged_before_reranking() -> None:
    """Test 10: Multi-speaker candidates are globally merged BEFORE reranking."""
    facts = [
        MemoryFact(
            id="f_alice",
            content="Alice memory",
            user_id="u1",
            metadata={"speaker": "Alice"},
        ),
        MemoryFact(
            id="f_bob",
            content="Bob memory",
            user_id="u1",
            metadata={"speaker": "Bob"},
        ),
    ]
    store = FakeMemoryStore(facts=facts, speakers=["Alice", "Bob"])
    fake_reranker = FakeReranker(scores={"f_bob": 0.99, "f_alice": 0.1})

    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    # Query mentions both Alice and Bob
    res = await retriever.retrieve_adaptive(
        query="Talk with Alice and Bob",
        user_id="u1",
        top_k=2,
        candidate_k=4,
        use_reranker=True,
    )

    assert len(fake_reranker.calls) == 1
    seen_ids = [c.id for c in fake_reranker.calls[0]["candidates"]]
    assert "f_alice" in seen_ids and "f_bob" in seen_ids
    assert [f.id for f in res.memories] == ["f_bob", "f_alice"]


@pytest.mark.asyncio
async def test_total_candidate_budget_remains_fixed() -> None:
    """Test 11: Total candidate budget remains fixed across multi-speaker routing."""
    facts = [
        MemoryFact(
            id=f"fa_{i}", content=f"a_{i}", user_id="u1", metadata={"speaker": "Alice"}
        )
        for i in range(5)
    ] + [
        MemoryFact(
            id=f"fb_{i}", content=f"b_{i}", user_id="u1", metadata={"speaker": "Bob"}
        )
        for i in range(5)
    ]
    store = FakeMemoryStore(facts=facts, speakers=["Alice", "Bob"])
    fake_reranker = FakeReranker()

    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    await retriever.retrieve_adaptive(
        query="Alice and Bob query",
        user_id="u1",
        top_k=3,
        candidate_k=4,
        use_reranker=True,
    )

    assert len(fake_reranker.calls[0]["candidates"]) <= 4


@pytest.mark.asyncio
async def test_final_top_k_remains_fixed() -> None:
    """Test 12: Final top_k remains fixed regardless of candidate_k."""
    facts = [
        MemoryFact(id=f"f{i}", content=f"c{i}", user_id="u1")
        for i in range(10)
    ]
    store = FakeMemoryStore(facts=facts)
    fake_reranker = FakeReranker()
    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    res = await retriever.retrieve_hybrid(
        query="test",
        user_id="u1",
        top_k=3,
        candidate_k=8,
        use_reranker=True,
    )
    assert len(res) == 3


@pytest.mark.asyncio
async def test_reranking_changes_ordering_when_mocked_scores_indicate() -> None:
    """Test 13: Reranking changes ordering when mocked scores indicate it should."""
    facts = [
        MemoryFact(id="f1", content="low sem high rerank", user_id="u1"),
        MemoryFact(id="f2", content="high sem low rerank", user_id="u1"),
    ]
    store = FakeMemoryStore(facts=facts, scores={"f1": 0.2, "f2": 0.9})
    fake_reranker = FakeReranker(scores={"f1": 0.99, "f2": 0.01})

    retriever = MemoryRetriever(
        store=store,
        embedding_service=FakeEmbeddingService(),
        reranker=fake_reranker,
    )

    unranked = await retriever.retrieve_hybrid(
        query="q", user_id="u1", top_k=2, use_reranker=False
    )
    assert [f.id for f in unranked] == ["f2", "f1"]

    reranked = await retriever.retrieve_hybrid(
        query="q", user_id="u1", top_k=2, use_reranker=True
    )
    assert [f.id for f in reranked] == ["f1", "f2"]


@pytest.mark.asyncio
async def test_reranking_disabled_produces_same_ordering() -> None:
    """Test 14: Reranking disabled produces the exact same ordering as existing pipeline."""
    facts = [
        MemoryFact(id="f1", content="a", user_id="u1"),
        MemoryFact(id="f2", content="b", user_id="u1"),
    ]
    store = FakeMemoryStore(facts=facts, scores={"f1": 0.7, "f2": 0.3})
    retriever = MemoryRetriever(
        store=store, embedding_service=FakeEmbeddingService()
    )

    res_default = await retriever.retrieve_hybrid(query="q", user_id="u1", top_k=2)
    res_explicit = await retriever.retrieve_hybrid(
        query="q", user_id="u1", top_k=2, use_reranker=False
    )

    assert [f.id for f in res_default] == [f.id for f in res_explicit]


# ---------------------------------------------------------------------------
# Configuration Tests
# ---------------------------------------------------------------------------


def test_retrieval_config_defaults_backward_compatible() -> None:
    """Test 15: RetrievalConfig defaults are backward compatible."""
    config = RetrievalConfig()
    assert config.mode == "flat"
    assert config.top_k == 5
    assert config.use_reranker is False
    assert config.semantic_weight == 0.5
    assert config.bm25_weight == 0.5


def test_invalid_weights_and_config_raise_clear_errors() -> None:
    """Test 16: Invalid weights/configurations raise clear errors."""
    with pytest.raises(ValueError, match="Invalid retrieval mode"):
        RetrievalConfig(mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative"):
        RetrievalConfig(semantic_weight=-0.1)

    with pytest.raises(ValueError, match="positive"):
        RetrievalConfig(
            semantic_weight=0, bm25_weight=0, temporal_weight=0, speaker_weight=0
        )

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        RetrievalConfig(top_k=0)


@pytest.mark.asyncio
async def test_all_four_retrieval_modes_represented() -> None:
    """Test 17: All four retrieval modes (flat, hard, soft, adaptive) can be represented and executed."""
    facts = [
        MemoryFact(
            id="f1", content="Alice fact", user_id="u1", metadata={"speaker": "Alice"}
        ),
        MemoryFact(
            id="f2", content="Bob fact", user_id="u1", metadata={"speaker": "Bob"}
        ),
    ]
    store = FakeMemoryStore(facts=facts, speakers=["Alice", "Bob"])
    retriever = MemoryRetriever(
        store=store, embedding_service=FakeEmbeddingService()
    )

    # 1. Flat mode
    res_flat = await retriever.retrieve_with_config(
        query="fact", user_id="u1", config=RetrievalConfig(mode="flat")
    )
    assert res_flat.retrieval_mode == "flat"
    assert len(res_flat.memories) > 0

    # 2. Hard mode
    res_hard = await retriever.retrieve_with_config(
        query="fact",
        user_id="u1",
        config=RetrievalConfig(mode="hard", speaker="Alice"),
    )
    assert res_hard.retrieval_mode == "hard"
    assert all(f.metadata.get("speaker") == "Alice" for f in res_hard.memories)

    # 3. Soft mode
    res_soft = await retriever.retrieve_with_config(
        query="fact",
        user_id="u1",
        config=RetrievalConfig(
            mode="soft", target_speaker="Bob", speaker_weight=0.5
        ),
    )
    assert res_soft.retrieval_mode == "soft"

    # 4. Adaptive mode
    res_adapt = await retriever.retrieve_with_config(
        query="Ask Alice something",
        user_id="u1",
        config=RetrievalConfig(mode="adaptive"),
    )
    assert res_adapt.retrieval_mode == "adaptive"
    assert res_adapt.routing_decision is not None
    assert res_adapt.routing_decision.speakers == ["Alice"]
