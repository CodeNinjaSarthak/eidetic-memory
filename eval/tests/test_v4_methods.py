from __future__ import annotations

from pathlib import Path
import sys

_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

import pytest
from unittest.mock import AsyncMock, patch

from eval.config import ExperimentConfig
from eval.oracle import (
    resolve_pool_matched_gold_turns,
    resolve_pool_matched_turns,
    resolve_speakers,
)
from retrieval.config import RetrievalConfig
from retrieval.retriever import MemoryRetriever
from storage.models import MemoryFact


class DummyEmbeddingService:
    async def embed(self, text: str) -> list[float]:
        return [0.1] * 768

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 768 for _ in texts]


class DummyMemoryStore:
    def __init__(self, facts: list[MemoryFact], scores: dict[str, float] | None = None) -> None:
        self.facts = facts
        self.scores = scores or {}

    async def list_speakers(self, user_id: str) -> list[str]:
        spks = [f.metadata.get("speaker") for f in self.facts if isinstance(f.metadata, dict)]
        return list(dict.fromkeys(s for s in spks if s))

    async def search_scored(self, user_id: str, query_embedding: list[float], top_k: int, speaker=None, session_id=None):
        from storage.models import MemorySearchResult
        matched = []
        for f in self.facts:
            f_spk = f.metadata.get("speaker") if isinstance(f.metadata, dict) else None
            if speaker is not None:
                if isinstance(speaker, str) and f_spk != speaker:
                    continue
                if isinstance(speaker, (list, tuple, set)) and f_spk not in set(speaker):
                    continue
            sc = self.scores.get(f.id, 0.8)
            matched.append(MemorySearchResult(fact=f, score=sc))
        matched.sort(key=lambda x: -x.score)
        return matched[:top_k]

    async def list(self, user_id: str, speaker=None, session_id=None):
        matched = []
        for f in self.facts:
            f_spk = f.metadata.get("speaker") if isinstance(f.metadata, dict) else None
            if speaker is not None:
                if isinstance(speaker, str) and f_spk != speaker:
                    continue
                if isinstance(speaker, (list, tuple, set)) and f_spk not in set(speaker):
                    continue
            matched.append(f)
        matched.sort(key=lambda f: -self.scores.get(f.id, 0.8))
        return matched


def test_pool_matched_turns_size_and_determinism():
    turn_map = {f"D1:{i}": ("Caroline" if i % 2 == 0 else "Melanie") for i in range(1, 21)}
    gold_speakers = ["Caroline"]  # 10 turns
    
    # Check deterministic sampling
    t1 = resolve_pool_matched_turns("q1", gold_speakers, turn_map, seed=42)
    t2 = resolve_pool_matched_turns("q1", gold_speakers, turn_map, seed=42)
    assert t1 == t2
    assert len(t1) == 10  # equals gold speaker's turn count

    # Different question id yields different subset
    t3 = resolve_pool_matched_turns("q2", gold_speakers, turn_map, seed=42)
    assert t1 != t3
    assert len(t3) == 10


def test_adaptive_mixed_no_gold_leakage():
    turn_map = {"D1:1": "Caroline", "D1:2": "Melanie"}
    question = "What did Caroline research about photography?"
    
    # Gold speakers parameter is passed as empty list to demonstrate no gold leakage
    spks = resolve_speakers("predicted", question, "q_test", gold_speakers=[], turn_speaker_map=turn_map)
    assert spks == ["Caroline"]

    # When no speaker is named, router returns empty
    neutral_question = "What happened on Friday?"
    spks_neutral = resolve_speakers("predicted", neutral_question, "q_test2", gold_speakers=[], turn_speaker_map=turn_map)
    assert spks_neutral == []


@pytest.mark.asyncio
async def test_adaptive_mixed_fixed_budget_and_deduplication():
    # Construct 10 Caroline facts and 10 Melanie facts
    facts = []
    scores = {}
    for i in range(10):
        fid = f"c_{i}"
        facts.append(MemoryFact(id=fid, user_id="u1", content=f"Caroline fact {i}", metadata={"speaker": "Caroline"}, source_message_ids=[f"D1:{i}"]))
        scores[fid] = 0.8
    for i in range(10):
        fid = f"m_{i}"
        facts.append(MemoryFact(id=fid, user_id="u1", content=f"Melanie fact {i}", metadata={"speaker": "Melanie"}, source_message_ids=[f"D2:{i}"]))
        # Give first 3 Melanie facts high flat relevance
        scores[fid] = 0.9 if i < 3 else 0.5

    store = DummyMemoryStore(facts, scores=scores)
    retriever = MemoryRetriever(store=store, embedding_service=DummyEmbeddingService(), top_k=10)

    config = RetrievalConfig(
        mode="adaptive_mixed",
        top_k=10,
        semantic_k=10,
        bm25_k=10,
        mixed_alpha=0.7,
    )

    result = await retriever.retrieve_with_config(
        query="What did Caroline do?",
        user_id="u1",
        config=config,
    )

    # Candidate budget and top_k: exactly 10
    assert len(result.memories) == 10
    # First 7 should be Caroline, next 3 should be from flat (Melanie facts with high score)
    speakers = [m.metadata.get("speaker") for m in result.memories]
    assert speakers[:7] == ["Caroline"] * 7
    assert speakers[7:10] == ["Melanie"] * 3
    # Total candidates deduplicated
    assert len(set(m.id for m in result.memories)) == 10


@pytest.mark.asyncio
async def test_adaptive_mixed_cat5_hedging():
    facts = [
        MemoryFact(id="c_1", user_id="u1", content="Caroline fact", metadata={"speaker": "Caroline"}, source_message_ids=["D1:1"]),
        MemoryFact(id="m_1", user_id="u1", content="Melanie race", metadata={"speaker": "Melanie"}, source_message_ids=["D1:2"]),
    ]
    # In adversarial query, Melanie actually ran the race so her fact has higher relevance
    scores = {"m_1": 0.95, "c_1": 0.5}
    store = DummyMemoryStore(facts, scores=scores)
    retriever = MemoryRetriever(store=store, embedding_service=DummyEmbeddingService(), top_k=2)

    config = RetrievalConfig(
        mode="adaptive_mixed",
        top_k=2,
        mixed_alpha=0.8,
        mixed_strategy="cat5_hedged",
    )

    # Attribution marker "realize" triggers hedging alpha to min(0.8, 0.5) = 0.5
    result = await retriever.retrieve_with_config(
        query="What did Caroline realize after the race?",
        user_id="u1",
        config=config,
    )
    assert len(result.memories) == 2
    ids = [m.id for m in result.memories]
    assert "c_1" in ids and "m_1" in ids


@pytest.mark.asyncio
async def test_soft_with_reranker_and_temporal_predicted():
    # Verify that ExperimentConfig correctly produces a RetrievalConfig with soft_speakers,
    # use_reranker, and temporal_weight for runner execution
    cfg = ExperimentConfig(
        retrieval_mode="soft",
        speaker_source="predicted",
        use_reranker=True,
        temporal_weight=0.1,
        speaker_weight=0.2,
    )
    turn_map = {"D1:1": "Caroline", "D1:2": "Melanie"}
    question = "What did Caroline do?"
    cond_speakers = resolve_speakers(
        cfg.speaker_source, question, "q_1", gold_speakers=[], turn_speaker_map=turn_map
    )
    assert cond_speakers == ["Caroline"]

    ret_config = cfg.to_retrieval_config(soft_speakers=cond_speakers)
    assert ret_config.mode == "soft"
    assert ret_config.soft_speakers == ["Caroline"]
    assert ret_config.use_reranker is True
    assert ret_config.temporal_weight == 0.1
    assert ret_config.speaker_weight == 0.2


def test_pool_matched_gold_contains_gold_and_matches_size():
    turn_map = {f"D1:{i}": ("Caroline" if i % 2 == 0 else "Melanie") for i in range(1, 21)}
    gold_speakers = ["Caroline"]  # 10 Caroline turns in total
    gold_evidence = ["D1:2", "D1:4"]  # Caroline turns

    # Check that pool_matched_gold always contains gold evidence turns
    t1 = resolve_pool_matched_gold_turns("q1", gold_evidence, gold_speakers, turn_map, seed=42)
    assert set(gold_evidence).issubset(t1)
    assert len(t1) == 10  # pool size matches gold speaker turn count

    # Determinism
    t2 = resolve_pool_matched_gold_turns("q1", gold_evidence, gold_speakers, turn_map, seed=42)
    assert t1 == t2

    # Different question id yields different random non-gold turns, but still retains gold evidence
    t3 = resolve_pool_matched_gold_turns("q2", gold_evidence, gold_speakers, turn_map, seed=42)
    assert set(gold_evidence).issubset(t3)
    assert len(t3) == 10
    assert t1 != t3


@pytest.mark.asyncio
async def test_recency_baseline_orders_by_session_date():
    facts = [
        MemoryFact(
            id="old_fact",
            user_id="u1",
            content="old fact",
            metadata={"session_datetime": "2023-01-15T10:00:00+00:00", "dia_id": "D1:1"},
            source_message_ids=["D1:1"],
        ),
        MemoryFact(
            id="newest_fact",
            user_id="u1",
            content="newest fact",
            metadata={"session_datetime": "2023-12-01T10:00:00+00:00", "dia_id": "D20:1"},
            source_message_ids=["D20:1"],
        ),
        MemoryFact(
            id="middle_fact",
            user_id="u1",
            content="middle fact",
            metadata={"session_datetime": "2023-06-20T10:00:00+00:00", "dia_id": "D10:1"},
            source_message_ids=["D10:1"],
        ),
    ]

    # Scores are deliberately inverted to confirm relevance is ignored
    scores = {"old_fact": 0.99, "middle_fact": 0.50, "newest_fact": 0.10}
    store = DummyMemoryStore(facts, scores=scores)
    retriever = MemoryRetriever(store=store, embedding_service=DummyEmbeddingService(), top_k=3)

    config = RetrievalConfig(mode="recency", top_k=3)
    result = await retriever.retrieve_with_config(
        query="completely irrelevant query",
        user_id="u1",
        config=config,
    )

    assert result.retrieval_mode == "recency"
    assert len(result.memories) == 3
    retrieved_ids = [m.id for m in result.memories]
    # Must be sorted newest to oldest regardless of relevance score
    assert retrieved_ids == ["newest_fact", "middle_fact", "old_fact"]


