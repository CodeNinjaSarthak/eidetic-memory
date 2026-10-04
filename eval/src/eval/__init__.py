"""Evaluation layer for retrieval and QA experiments."""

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
    AggregatedQAEvaluationResult,
    CategorySummary,
    QACategorySummary,
    QAEvaluationResult,
    RetrievalEvaluationResult,
)
from .oracle import OracleSpeakerRouter, oracle_speakers_from_evidence
from .qa_aggregation import aggregate_qa_results
from .qa_generator import format_qa_context, generate_qa_answer
from .qa_metrics import (
    calculate_adversarial_metrics,
    exact_match_score,
    normalize_answer,
    token_f1_score,
)
from .runner import ExperimentRunner

__all__ = [
    "CATEGORIES",
    "AggregatedEvaluationResult",
    "AggregatedQAEvaluationResult",
    "CategorySummary",
    "ExperimentConfig",
    "ExperimentRunner",
    "OracleSpeakerRouter",
    "QACategorySummary",
    "QAEvaluationResult",
    "RetrievalEvaluationResult",
    "aggregate_qa_results",
    "aggregate_results",
    "build_turn_speaker_map",
    "calculate_adversarial_metrics",
    "compute_evidence_coverage_at_k",
    "compute_hit_at_k",
    "compute_mrr",
    "evaluate_retrieval_query",
    "exact_match_score",
    "extract_gold_evidence",
    "extract_qa_entries",
    "format_qa_context",
    "generate_qa_answer",
    "load_locomo_dataset",
    "match_provenance",
    "normalize_answer",
    "oracle_speakers_from_evidence",
    "token_f1_score",
]
