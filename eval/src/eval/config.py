"""Declarative experiment configuration schema and parser."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from retrieval.config import RetrievalConfig, RetrievalMode


@dataclass
class ExperimentConfig:
    """Declarative specification of a retrieval experiment run."""

    run_name: str = "default_experiment"
    retrieval_mode: RetrievalMode = "flat"

    semantic_k: int | None = None
    bm25_k: int | None = None
    candidate_k: int | None = None
    evaluation_k: int | None = None
    top_k: int = 10

    semantic_weight: float = 0.5
    bm25_weight: float = 0.5
    temporal_weight: float = 0.0
    speaker_weight: float = 0.0
    # Where hard/soft/oracle speakers come from: gold|predicted|wrong|random.
    # "gold" leaks gold evidence speakers and is an UPPER BOUND, not a practical method.
    speaker_source: str = "gold"
    speaker_seed: int = 0

    use_reranker: bool = False
    reranker_model_name: str | None = None

    mixed_alpha: float = 0.7
    mixed_strategy: str = "standard"

    dataset: str = "locomo"
    split: str = "test"

    def to_retrieval_config(
        self,
        speaker: str | None = None,
        target_speaker: str | None = None,
        oracle_speakers: list[str] | None = None,
        hard_speakers: list[str] | None = None,
        soft_speakers: list[str] | None = None,
        allowed_turn_ids: set[str] | None = None,
    ) -> RetrievalConfig:
        """Convert ExperimentConfig into a unified RetrievalConfig.

        Args:
            speaker: Speaker name for hard speaker isolation mode.
            target_speaker: Target speaker name for soft speaker mode.
            oracle_speakers: List of gold evidence speaker names for oracle mode.
            hard_speakers: List of hard speaker constraints.
            soft_speakers: List of target speakers for soft relevance weighting.
            allowed_turn_ids: Set of allowed turn IDs for pool-size-matched control.

        Returns:
            RetrievalConfig instance.
        """
        return RetrievalConfig(
            mode=self.retrieval_mode,
            top_k=self.top_k,
            semantic_k=self.semantic_k,
            bm25_k=self.bm25_k,
            candidate_k=self.candidate_k,
            evaluation_k=self.evaluation_k,
            semantic_weight=self.semantic_weight,
            bm25_weight=self.bm25_weight,
            temporal_weight=self.temporal_weight,
            speaker_weight=self.speaker_weight,
            use_reranker=self.use_reranker,
            reranker_model_name=self.reranker_model_name,
            speaker=speaker,
            target_speaker=target_speaker,
            oracle_speakers=oracle_speakers,
            hard_speakers=hard_speakers,
            soft_speakers=soft_speakers,
            mixed_alpha=self.mixed_alpha,
            mixed_strategy=self.mixed_strategy,
            allowed_turn_ids=allowed_turn_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        """Instantiate ExperimentConfig from dictionary."""
        return cls(**data)
