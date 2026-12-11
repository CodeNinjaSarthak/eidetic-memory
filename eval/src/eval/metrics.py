"""Metric calculation and provenance matching routines for retrieval evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .models import RetrievalEvaluationResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    from retrieval.config import RetrievalResult
    from storage.models import MemoryFact


K_VALUES = [5, 10, 20, 30, 50, 100]


import re


def extract_gold_evidence(qa_entry: dict[str, Any]) -> list[str]:
    """Extract gold evidence turn IDs for a question from LoCoMo evaluation dataset representation.

    Args:
        qa_entry: QA dictionary from LoCoMo dataset or extracted QA entry.

    Returns:
        List of gold evidence turn IDs (e.g. ["D1:3", "D2:5"]).
    """
    evidence = qa_entry.get("gold_evidence_ids")
    if evidence is None:
        evidence = qa_entry.get("evidence", [])

    if isinstance(evidence, str):
        evidence = [evidence]

    if not isinstance(evidence, list):
        return []

    result: list[str] = []
    pattern = re.compile(r"D\d+:\d+")
    for item in evidence:
        if item is not None and str(item).strip():
            matches = pattern.findall(str(item))
            result.extend(matches)

    return result



def match_provenance(
    memory_source_message_ids: Sequence[str],
    gold_evidence_ids: Sequence[str],
) -> bool:
    """Determine if a memory fact matches gold evidence via source_message_ids provenance.

    A retrieved memory is evidence-relevant if:
        intersection(memory.source_message_ids, gold_evidence_ids) is non-empty.

    Args:
        memory_source_message_ids: Message/turn IDs associated with the retrieved memory.
        gold_evidence_ids: Gold evidence turn IDs for the question.

    Returns:
        True if there is a non-empty intersection, False otherwise.
    """
    if not memory_source_message_ids or not gold_evidence_ids:
        return False

    return bool(set(memory_source_message_ids) & set(gold_evidence_ids))


def compute_hit_at_k(
    retrieved_memories: Sequence[MemoryFact],
    gold_evidence_ids: Sequence[str],
    k: int,
) -> float | None:
    """Compute Any-Gold Hit@K metric (1.0 if top-K contains at least one gold evidence turn, 0.0 otherwise).

    Args:
        retrieved_memories: Ranked list of retrieved MemoryFact objects.
        gold_evidence_ids: Gold evidence turn IDs.
        k: Retrieval depth cut-off.

    Returns:
        1.0 for hit, 0.0 for miss, or None if gold_evidence_ids is empty.
    """
    if not gold_evidence_ids:
        return None

    top_k_memories = retrieved_memories[:k]
    for memory in top_k_memories:
        if match_provenance(memory.source_message_ids, gold_evidence_ids):
            return 1.0

    return 0.0


def compute_evidence_coverage_at_k(
    retrieved_memories: Sequence[MemoryFact],
    gold_evidence_ids: Sequence[str],
    k: int,
) -> float | None:
    """Compute Evidence Recall@K (coverage ratio of total unique gold evidence turns retrieved in top K).

    Args:
        retrieved_memories: Ranked list of retrieved MemoryFact objects.
        gold_evidence_ids: Gold evidence turn IDs.
        k: Retrieval depth cut-off.

    Returns:
        Float in [0.0, 1.0] representing ratio of gold evidence turns retrieved, or None if gold_evidence_ids is empty.
    """
    if not gold_evidence_ids:
        return None

    gold_set = set(gold_evidence_ids)
    found_gold: set[str] = set()

    for memory in retrieved_memories[:k]:
        if memory.source_message_ids:
            found_gold.update(set(memory.source_message_ids) & gold_set)

    return len(found_gold) / float(len(gold_set))


def compute_mrr(
    retrieved_memories: Sequence[MemoryFact],
    gold_evidence_ids: Sequence[str],
) -> float | None:
    """Compute Mean Reciprocal Rank (MRR) based on the 1-indexed rank of the first relevant memory.

    Args:
        retrieved_memories: Ranked list of retrieved MemoryFact objects.
        gold_evidence_ids: Gold evidence turn IDs.

    Returns:
        1.0 / rank of first relevant memory, 0.0 if no relevant memory retrieved, or None if gold_evidence_ids is empty.
    """
    if not gold_evidence_ids:
        return None

    for rank_idx, memory in enumerate(retrieved_memories, start=1):
        if match_provenance(memory.source_message_ids, gold_evidence_ids):
            return 1.0 / float(rank_idx)

    return 0.0


def evaluate_retrieval_query(
    question_id: str,
    category: int,
    gold_evidence_ids: list[str],
    retrieval_result: RetrievalResult,
    run_name: str = "default_experiment",
    configured_budgets: dict[str, Any] | None = None,
) -> RetrievalEvaluationResult:
    """Construct a detailed query-level evaluation result for a single question.

    Args:
        question_id: Identifier for the question.
        category: Question category code.
        gold_evidence_ids: List of gold evidence turn IDs.
        retrieval_result: RetrievalResult output from retriever.
        run_name: Name of current experiment run.
        configured_budgets: Configured candidate and retrieval budgets.

    Returns:
        Structured RetrievalEvaluationResult.
    """
    memories = retrieval_result.memories
    retrieved_memory_ids = [m.id for m in memories]
    final_retrieved_memory_ids = [m.id for m in retrieval_result.final_memories]

    retrieved_source_message_ids: list[str] = []
    missing_provenance_count = 0

    for m in memories:
        if m.source_message_ids:
            retrieved_source_message_ids.extend(m.source_message_ids)
        else:
            missing_provenance_count += 1

    hit_5 = compute_hit_at_k(memories, gold_evidence_ids, 5)
    hit_10 = compute_hit_at_k(memories, gold_evidence_ids, 10)
    hit_20 = compute_hit_at_k(memories, gold_evidence_ids, 20)
    hit_30 = compute_hit_at_k(memories, gold_evidence_ids, 30)
    hit_50 = compute_hit_at_k(memories, gold_evidence_ids, 50)
    hit_100 = compute_hit_at_k(memories, gold_evidence_ids, 100)

    cov_5 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 5)
    cov_10 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 10)
    cov_20 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 20)
    cov_30 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 30)
    cov_50 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 50)
    cov_100 = compute_evidence_coverage_at_k(memories, gold_evidence_ids, 100)

    mrr = compute_mrr(memories, gold_evidence_ids)

    routing_mode = retrieval_result.routing_decision.mode if retrieval_result.routing_decision else None
    routed_speakers = (
        retrieval_result.routing_decision.speakers if retrieval_result.routing_decision else []
    )

    return RetrievalEvaluationResult(
        run_name=run_name,
        question_id=question_id,
        category=category,
        retrieval_mode=retrieval_result.retrieval_mode,
        gold_evidence_ids=gold_evidence_ids,
        retrieved_memory_ids=retrieved_memory_ids,
        retrieved_source_message_ids=retrieved_source_message_ids,
        final_retrieved_memory_ids=final_retrieved_memory_ids,
        recall_at_5=hit_5,
        recall_at_10=hit_10,
        recall_at_20=hit_20,
        recall_at_30=hit_30,
        recall_at_50=hit_50,
        recall_at_100=hit_100,
        evidence_coverage_at_5=cov_5,
        evidence_coverage_at_10=cov_10,
        evidence_coverage_at_20=cov_20,
        evidence_coverage_at_30=cov_30,
        evidence_coverage_at_50=cov_50,
        evidence_coverage_at_100=cov_100,
        mrr=mrr,
        routing_mode=routing_mode,
        routed_speakers=routed_speakers,
        candidate_count=retrieval_result.candidate_count,
        reranked=retrieval_result.reranked,
        reranker_candidate_count=retrieval_result.reranker_candidate_count,
        latency_ms=retrieval_result.latency_ms or 0.0,
        configured_budgets=configured_budgets or {},
        missing_provenance_count=missing_provenance_count,
    )
