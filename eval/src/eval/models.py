"""Data structures for retrieval evaluation results and aggregation outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass
class RetrievalEvaluationResult:
    """Structured evaluation result for a single question."""

    question_id: str
    category: int
    retrieval_mode: str
    gold_evidence_ids: list[str]
    retrieved_memory_ids: list[str]
    retrieved_source_message_ids: list[str]
    final_retrieved_memory_ids: list[str] = field(default_factory=list)

    recall_at_5: float | None = None
    recall_at_10: float | None = None
    recall_at_20: float | None = None
    recall_at_30: float | None = None
    recall_at_50: float | None = None
    recall_at_100: float | None = None

    evidence_coverage_at_5: float | None = None
    evidence_coverage_at_10: float | None = None
    evidence_coverage_at_20: float | None = None
    evidence_coverage_at_30: float | None = None
    evidence_coverage_at_50: float | None = None
    evidence_coverage_at_100: float | None = None

    mrr: float | None = None

    routing_mode: str | None = None
    routed_speakers: list[str] = field(default_factory=list)

    candidate_count: int = 0
    reranked: bool = False
    reranker_candidate_count: int = 0

    latency_ms: float = 0.0

    run_name: str = "default_experiment"
    configured_budgets: dict[str, Any] = field(default_factory=dict)
    missing_provenance_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert result object to dictionary."""
        return asdict(self)

    def to_jsonl(self) -> str:
        """Convert result object to single-line JSON string for logging."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class CategorySummary:
    """Metric summary for a specific question category."""

    category: int
    category_label: str
    total_queries: int
    usable_gold_queries: int

    mean_recall_at_5: float | None = None
    mean_recall_at_10: float | None = None
    mean_recall_at_20: float | None = None
    mean_recall_at_30: float | None = None
    mean_recall_at_50: float | None = None
    mean_recall_at_100: float | None = None

    mean_evidence_coverage_at_5: float | None = None
    mean_evidence_coverage_at_10: float | None = None
    mean_evidence_coverage_at_20: float | None = None
    mean_evidence_coverage_at_30: float | None = None
    mean_evidence_coverage_at_50: float | None = None
    mean_evidence_coverage_at_100: float | None = None

    mean_mrr: float | None = None


@dataclass
class AggregatedEvaluationResult:
    """Aggregated evaluation result across a dataset evaluation run."""

    run_name: str
    total_queries: int
    usable_gold_queries: int

    mean_recall_at_5: float | None = None
    mean_recall_at_10: float | None = None
    mean_recall_at_20: float | None = None
    mean_recall_at_30: float | None = None
    mean_recall_at_50: float | None = None
    mean_recall_at_100: float | None = None

    mean_evidence_coverage_at_5: float | None = None
    mean_evidence_coverage_at_10: float | None = None
    mean_evidence_coverage_at_20: float | None = None
    mean_evidence_coverage_at_30: float | None = None
    mean_evidence_coverage_at_50: float | None = None
    mean_evidence_coverage_at_100: float | None = None

    mean_mrr: float | None = None

    mean_latency_ms: float = 0.0
    median_latency_ms: float = 0.0
    mean_candidate_count: float = 0.0

    by_category: dict[str, CategorySummary] = field(default_factory=dict)
    single_speaker_summary: dict[str, Any] = field(default_factory=dict)
    cross_speaker_summary: dict[str, Any] = field(default_factory=dict)
    temporal_summary: dict[str, Any] = field(default_factory=dict)
    non_temporal_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert aggregate summary object to dictionary."""
        d = asdict(self)
        return d


@dataclass
class QAEvaluationResult:
    """Structured QA evaluation result for a single question."""

    question_id: str
    category: int
    question: str
    generated_answer: str
    retrieved_memory_ids: list[str]
    final_retrieved_memory_ids: list[str]
    gold_evidence_ids: list[str]
    retrieval_mode: str

    reference_answer: str | None = None
    adversarial_answer: str | None = None

    exact_match: float | None = None
    token_f1: float | None = None
    adversarial_answer_match: float | None = None
    adversarial_resistance: float | None = None

    routing_mode: str | None = None
    routing_speakers: list[str] = field(default_factory=list)

    candidate_count: int = 0
    retrieval_latency_ms: float = 0.0
    qa_latency_ms: float = 0.0
    run_name: str = "default_qa_experiment"

    def to_dict(self) -> dict[str, Any]:
        """Convert result object to dictionary."""
        return asdict(self)

    def to_jsonl(self) -> str:
        """Convert result object to single-line JSON string for logging."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class QACategorySummary:
    """QA metric summary for a specific question category."""

    category: int
    category_label: str
    total_queries: int

    mean_exact_match: float | None = None
    mean_token_f1: float | None = None
    mean_adversarial_answer_match: float | None = None
    mean_adversarial_resistance: float | None = None


@dataclass
class AggregatedQAEvaluationResult:
    """Aggregated evaluation summary for a QA evaluation run."""

    run_name: str
    total_queries: int

    overall_exact_match: float | None = None
    overall_token_f1: float | None = None

    category_5_adversarial_answer_match: float | None = None
    category_5_adversarial_resistance: float | None = None

    mean_retrieval_latency_ms: float = 0.0
    median_retrieval_latency_ms: float = 0.0
    mean_qa_latency_ms: float = 0.0
    median_qa_latency_ms: float = 0.0

    by_category: dict[str, QACategorySummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert aggregate summary object to dictionary."""
        return asdict(self)

