"""Result aggregation and category/split analysis utilities for evaluation runs."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

from .locomo_loader import CATEGORIES
from .models import (
    AggregatedEvaluationResult,
    CategorySummary,
    RetrievalEvaluationResult,
)


def _mean(values: Sequence[float | None]) -> float | None:
    """Compute mean of non-None float values, returning None if no valid values exist."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / float(len(valid))


def _build_summary_dict(results: Sequence[RetrievalEvaluationResult]) -> dict[str, Any]:
    """Helper to compute mean metrics dictionary for a subset of evaluation results."""
    usable = [r for r in results if r.gold_evidence_ids]
    return {
        "total_queries": len(results),
        "usable_gold_queries": len(usable),
        "mean_recall_at_5": _mean([r.recall_at_5 for r in usable]),
        "mean_recall_at_10": _mean([r.recall_at_10 for r in usable]),
        "mean_recall_at_20": _mean([r.recall_at_20 for r in usable]),
        "mean_recall_at_30": _mean([r.recall_at_30 for r in usable]),
        "mean_recall_at_50": _mean([r.recall_at_50 for r in usable]),
        "mean_recall_at_100": _mean([r.recall_at_100 for r in usable]),
        "mean_evidence_coverage_at_5": _mean([r.evidence_coverage_at_5 for r in usable]),
        "mean_evidence_coverage_at_10": _mean([r.evidence_coverage_at_10 for r in usable]),
        "mean_evidence_coverage_at_20": _mean([r.evidence_coverage_at_20 for r in usable]),
        "mean_evidence_coverage_at_30": _mean([r.evidence_coverage_at_30 for r in usable]),
        "mean_evidence_coverage_at_50": _mean([r.evidence_coverage_at_50 for r in usable]),
        "mean_evidence_coverage_at_100": _mean([r.evidence_coverage_at_100 for r in usable]),
        "mean_mrr": _mean([r.mrr for r in usable]),
        "mean_latency_ms": sum(r.latency_ms for r in results) / float(len(results)) if results else 0.0,
        "mean_candidate_count": sum(r.candidate_count for r in results) / float(len(results)) if results else 0.0,
    }


def aggregate_results(
    results: Sequence[RetrievalEvaluationResult],
    turn_speaker_maps: dict[str, dict[str, str]] | None = None,
) -> AggregatedEvaluationResult:
    """Aggregate per-query evaluation results into overall and categorical metric summaries.

    Args:
        results: Sequence of RetrievalEvaluationResult objects.
        turn_speaker_maps: Optional dict mapping question_id -> turn_speaker_map for single/cross-speaker split.

    Returns:
        AggregatedEvaluationResult containing overall metrics, category breakdowns, and analytical splits.
    """
    if not results:
        return AggregatedEvaluationResult(
            run_name="empty",
            total_queries=0,
            usable_gold_queries=0,
        )

    run_name = results[0].run_name
    total_queries = len(results)
    usable_queries = [r for r in results if r.gold_evidence_ids]
    usable_count = len(usable_queries)

    latencies = [r.latency_ms for r in results]
    mean_lat = sum(latencies) / float(total_queries)
    median_lat = float(statistics.median(latencies))
    mean_cands = sum(r.candidate_count for r in results) / float(total_queries)

    # Per-category aggregation
    by_category: dict[str, CategorySummary] = {}
    categories_present = sorted({r.category for r in results})

    for cat_id in categories_present:
        cat_results = [r for r in results if r.category == cat_id]
        cat_usable = [r for r in cat_results if r.gold_evidence_ids]
        label = CATEGORIES.get(cat_id, f"Category_{cat_id}")

        by_category[str(cat_id)] = CategorySummary(
            category=cat_id,
            category_label=label,
            total_queries=len(cat_results),
            usable_gold_queries=len(cat_usable),
            mean_recall_at_5=_mean([r.recall_at_5 for r in cat_usable]),
            mean_recall_at_10=_mean([r.recall_at_10 for r in cat_usable]),
            mean_recall_at_20=_mean([r.recall_at_20 for r in cat_usable]),
            mean_recall_at_30=_mean([r.recall_at_30 for r in cat_usable]),
            mean_recall_at_50=_mean([r.recall_at_50 for r in cat_usable]),
            mean_recall_at_100=_mean([r.recall_at_100 for r in cat_usable]),
            mean_evidence_coverage_at_5=_mean([r.evidence_coverage_at_5 for r in cat_usable]),
            mean_evidence_coverage_at_10=_mean([r.evidence_coverage_at_10 for r in cat_usable]),
            mean_evidence_coverage_at_20=_mean([r.evidence_coverage_at_20 for r in cat_usable]),
            mean_evidence_coverage_at_30=_mean([r.evidence_coverage_at_30 for r in cat_usable]),
            mean_evidence_coverage_at_50=_mean([r.evidence_coverage_at_50 for r in cat_usable]),
            mean_evidence_coverage_at_100=_mean([r.evidence_coverage_at_100 for r in cat_usable]),
            mean_mrr=_mean([r.mrr for r in cat_usable]),
        )

    # Analytical splits: Temporal vs Non-temporal (Category 2 in LoCoMo dataset is explicitly 'Temporal')
    temporal_results = [r for r in results if r.category == 2]
    non_temporal_results = [r for r in results if r.category != 2]

    # Analytical splits: Single-speaker vs Cross-speaker gold evidence
    single_spk_results: list[RetrievalEvaluationResult] = []
    cross_spk_results: list[RetrievalEvaluationResult] = []

    for r in results:
        if not r.gold_evidence_ids:
            continue
        if turn_speaker_maps and r.question_id in turn_speaker_maps:
            spk_map = turn_speaker_maps[r.question_id]
            spks = {spk_map[eid] for eid in r.gold_evidence_ids if eid in spk_map}
            if len(spks) > 1:
                cross_spk_results.append(r)
            else:
                single_spk_results.append(r)
        else:
            # Infer from routed_speakers if turn_speaker_maps not passed
            if len(set(r.routed_speakers)) > 1:
                cross_spk_results.append(r)
            else:
                single_spk_results.append(r)

    return AggregatedEvaluationResult(
        run_name=run_name,
        total_queries=total_queries,
        usable_gold_queries=usable_count,
        mean_recall_at_5=_mean([r.recall_at_5 for r in usable_queries]),
        mean_recall_at_10=_mean([r.recall_at_10 for r in usable_queries]),
        mean_recall_at_20=_mean([r.recall_at_20 for r in usable_queries]),
        mean_recall_at_30=_mean([r.recall_at_30 for r in usable_queries]),
        mean_recall_at_50=_mean([r.recall_at_50 for r in usable_queries]),
        mean_recall_at_100=_mean([r.recall_at_100 for r in usable_queries]),
        mean_evidence_coverage_at_5=_mean([r.evidence_coverage_at_5 for r in usable_queries]),
        mean_evidence_coverage_at_10=_mean([r.evidence_coverage_at_10 for r in usable_queries]),
        mean_evidence_coverage_at_20=_mean([r.evidence_coverage_at_20 for r in usable_queries]),
        mean_evidence_coverage_at_30=_mean([r.evidence_coverage_at_30 for r in usable_queries]),
        mean_evidence_coverage_at_50=_mean([r.evidence_coverage_at_50 for r in usable_queries]),
        mean_evidence_coverage_at_100=_mean([r.evidence_coverage_at_100 for r in usable_queries]),
        mean_mrr=_mean([r.mrr for r in usable_queries]),
        mean_latency_ms=mean_lat,
        median_latency_ms=median_lat,
        mean_candidate_count=mean_cands,
        by_category=by_category,
        single_speaker_summary=_build_summary_dict(single_spk_results),
        cross_speaker_summary=_build_summary_dict(cross_spk_results),
        temporal_summary=_build_summary_dict(temporal_results),
        non_temporal_summary=_build_summary_dict(non_temporal_results),
    )
