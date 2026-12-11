"""Result aggregation utilities for QA evaluation runs."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from .locomo_loader import CATEGORIES
from .models import AggregatedQAEvaluationResult, QACategorySummary, QAEvaluationResult


def _mean(values: Sequence[float | None]) -> float | None:
    """Compute mean of non-None float values, returning None if no valid values exist."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / float(len(valid))


def aggregate_qa_results(
    results: Sequence[QAEvaluationResult],
) -> AggregatedQAEvaluationResult:
    """Aggregate per-query QA evaluation results into overall and categorical summaries.

    Args:
        results: Sequence of QAEvaluationResult objects.

    Returns:
        AggregatedQAEvaluationResult containing overall EM/F1 for Categories 1-4,
        adversarial metrics for Category 5, per-category breakdowns, and QA latencies.
    """
    if not results:
        return AggregatedQAEvaluationResult(
            run_name="empty",
            total_queries=0,
        )

    run_name = results[0].run_name
    total_queries = len(results)

    cat1_4_results = [r for r in results if r.category in (1, 2, 3, 4)]
    cat5_results = [r for r in results if r.category == 5]

    overall_em = _mean([r.exact_match for r in cat1_4_results])
    overall_f1 = _mean([r.token_f1 for r in cat1_4_results])

    cat5_adv_match = _mean([r.adversarial_answer_match for r in cat5_results])
    cat5_adv_res = _mean([r.adversarial_resistance for r in cat5_results])

    ret_latencies = [r.retrieval_latency_ms for r in results]
    mean_ret_lat = sum(ret_latencies) / float(total_queries)
    median_ret_lat = float(statistics.median(ret_latencies))

    qa_latencies = [r.qa_latency_ms for r in results]
    mean_qa_lat = sum(qa_latencies) / float(total_queries)
    median_qa_lat = float(statistics.median(qa_latencies))

    by_category: dict[str, QACategorySummary] = {}
    categories_present = sorted({r.category for r in results})

    for cat_id in categories_present:
        cat_results = [r for r in results if r.category == cat_id]
        label = CATEGORIES.get(cat_id, f"Category_{cat_id}")

        if cat_id == 5:
            em = None
            f1 = None
            adv_match = _mean([r.adversarial_answer_match for r in cat_results])
            adv_res = _mean([r.adversarial_resistance for r in cat_results])
        else:
            em = _mean([r.exact_match for r in cat_results])
            f1 = _mean([r.token_f1 for r in cat_results])
            adv_match = None
            adv_res = None

        by_category[str(cat_id)] = QACategorySummary(
            category=cat_id,
            category_label=label,
            total_queries=len(cat_results),
            mean_exact_match=em,
            mean_token_f1=f1,
            mean_adversarial_answer_match=adv_match,
            mean_adversarial_resistance=adv_res,
        )

    return AggregatedQAEvaluationResult(
        run_name=run_name,
        total_queries=total_queries,
        overall_exact_match=overall_em,
        overall_token_f1=overall_f1,
        category_5_adversarial_answer_match=cat5_adv_match,
        category_5_adversarial_resistance=cat5_adv_res,
        mean_retrieval_latency_ms=mean_ret_lat,
        median_retrieval_latency_ms=median_ret_lat,
        mean_qa_latency_ms=mean_qa_lat,
        median_qa_latency_ms=median_qa_lat,
        by_category=by_category,
    )
