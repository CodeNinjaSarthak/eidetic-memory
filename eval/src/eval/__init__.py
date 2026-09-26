"""Evaluation layer for retrieval experiments."""

from .aggregation import aggregate_results
from .config import ExperimentConfig
from .locomo_loader import (
    CATEGORIES,
    build_turn_speaker_map,
    extract_qa_entries,
    load_locomo_dataset,
)
from .metrics import (
    compute_evidence_coverage_at_k,
    compute_hit_at_k,
    compute_mrr,
    evaluate_retrieval_query,
    extract_gold_evidence,
    match_provenance,
)
from .models import (
    AggregatedEvaluationResult,
    CategorySummary,
    RetrievalEvaluationResult,
)
from .oracle import OracleSpeakerRouter, oracle_speakers_from_evidence
from .runner import ExperimentRunner

__all__ = [
    "CATEGORIES",
    "AggregatedEvaluationResult",
    "CategorySummary",
    "ExperimentConfig",
    "ExperimentRunner",
    "OracleSpeakerRouter",
    "RetrievalEvaluationResult",
    "aggregate_results",
    "build_turn_speaker_map",
    "compute_evidence_coverage_at_k",
    "compute_hit_at_k",
    "compute_mrr",
    "evaluate_retrieval_query",
    "extract_gold_evidence",
    "extract_qa_entries",
    "load_locomo_dataset",
    "match_provenance",
    "oracle_speakers_from_evidence",
]
