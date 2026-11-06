"""Unified retrieval configuration and result models for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from storage.models import MemoryFact

if TYPE_CHECKING:
    from retrieval.reranker import AbstractReranker
    from retrieval.speaker_router import RoutingDecision

RetrievalMode = Literal["flat", "hard", "soft", "adaptive", "oracle", "adaptive_mixed", "recency"]


@dataclass
class RetrievalConfig:
    """Unified configuration object for experiments and retrieval runs."""

    mode: RetrievalMode = "flat"
    top_k: int = 5
    semantic_k: int | None = None
    bm25_k: int | None = None
    candidate_k: int | None = None
    evaluation_k: int | None = None

    semantic_weight: float = 0.5
    bm25_weight: float = 0.5
    temporal_weight: float = 0.0
    speaker_weight: float = 0.0

    use_reranker: bool = False
    reranker: AbstractReranker | None = None
    reranker_model_name: str | None = None
    reranker_top_k: int | None = None

    speaker: str | None = None
    target_speaker: str | None = None
    reference_time: datetime | str | None = None
    oracle_speakers: list[str] | None = None
    hard_speakers: list[str] | None = None
    soft_speakers: list[str] | None = None

    # Mixed routing parameters (fixed candidate budget across speaker & flat branches)
    mixed_alpha: float = 0.7
    mixed_strategy: str = "standard"  # "standard" | "cat5_hedged"
    # Pool-matched turn restriction (control for candidate pool size independent of speaker)
    allowed_turn_ids: set[str] | None = None

    def __post_init__(self) -> None:
        valid_modes = {"flat", "hard", "soft", "adaptive", "oracle", "adaptive_mixed", "recency"}
        if self.mode not in valid_modes:
            raise ValueError(
                f"Invalid retrieval mode '{self.mode}'. Must be one of {valid_modes}"
            )

        if not (0.0 <= self.mixed_alpha <= 1.0):
            raise ValueError(f"mixed_alpha must be in [0.0, 1.0], got {self.mixed_alpha}")

        if (
            self.semantic_weight < 0
            or self.bm25_weight < 0
            or self.temporal_weight < 0
            or self.speaker_weight < 0
        ):
            raise ValueError("Retrieval weights must be non-negative")

        total_weight = (
            self.semantic_weight
            + self.bm25_weight
            + self.temporal_weight
            + self.speaker_weight
        )
        if total_weight <= 0:
            raise ValueError("At least one retrieval weight must be positive")

        if self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if self.candidate_k is not None and self.candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")

        if self.evaluation_k is not None and self.evaluation_k <= 0:
            raise ValueError("evaluation_k must be a positive integer")


@dataclass
class RetrievalResult:
    """Detailed result model returning memories and inspection metadata."""

    memories: list[MemoryFact]
    retrieval_mode: str
    routing_decision: RoutingDecision | None = None
    candidate_count: int = 0
    reranked: bool = False
    reranker_candidate_count: int = 0
    pre_rerank_scores: dict[str, float] | None = None
    reranker_scores: dict[str, float] | None = None
    latency_ms: float | None = None
    top_k: int = 5
    semantic_scores: dict[str, float] | None = None
    bm25_scores: dict[str, float] | None = None
    fused_scores: dict[str, float] | None = None

    @property
    def final_memories(self) -> list[MemoryFact]:
        """Return final downstream top_k memories."""
        return self.memories[: self.top_k]

