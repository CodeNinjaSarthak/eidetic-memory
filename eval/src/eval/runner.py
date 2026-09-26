"""Experiment runner executing retrieval evaluation queries and logging results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .aggregation import aggregate_results
from .config import ExperimentConfig
from .metrics import evaluate_retrieval_query, extract_gold_evidence
from .models import AggregatedEvaluationResult, RetrievalEvaluationResult
from .oracle import oracle_speakers_from_evidence

if TYPE_CHECKING:
    from retrieval.retriever import MemoryRetriever


class ExperimentRunner:
    """Orchestrates evaluation across a set of questions for a given ExperimentConfig."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    async def run_evaluation(
        self,
        qa_entries: list[dict[str, Any]],
        retriever: MemoryRetriever,
        user_id_fn: Any = None,
        jsonl_output_path: str | Path | None = None,
        summary_output_path: str | Path | None = None,
    ) -> tuple[list[RetrievalEvaluationResult], AggregatedEvaluationResult]:
        """Execute evaluation over QA entries asynchronously.

        Args:
            qa_entries: List of extracted QA entry dicts.
            retriever: Configured MemoryRetriever instance.
            user_id_fn: Optional callable (qa_entry -> user_id str) to resolve Qdrant user ID.
            jsonl_output_path: Path to write per-query JSONL logs.
            summary_output_path: Path to write aggregate JSON summary.

        Returns:
            Tuple of (list of per-query RetrievalEvaluationResults, AggregatedEvaluationResult).
        """
        results: list[RetrievalEvaluationResult] = []
        turn_speaker_maps: dict[str, dict[str, str]] = {}

        jsonl_file = None
        if jsonl_output_path:
            out_p = Path(jsonl_output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            jsonl_file = open(out_p, "w", encoding="utf-8")

        try:
            for entry in qa_entries:
                q_id = entry.get("question_id", "unknown_q")
                category = entry.get("category", 1)
                question = entry.get("question", "")
                sample_id = entry.get("sample_id", "")
                gold_evidence = extract_gold_evidence(entry)
                turn_map = entry.get("turn_speaker_map", {})
                turn_speaker_maps[q_id] = turn_map

                gold_speakers = oracle_speakers_from_evidence(gold_evidence, turn_map)

                if user_id_fn is not None:
                    user_id = user_id_fn(entry)
                else:
                    user_id = f"locomo_eval_{sample_id.replace('-', '_')}"

                mode = self.config.retrieval_mode
                if mode == "hard":
                    ret_config = self.config.to_retrieval_config(
                        hard_speakers=gold_speakers,
                        speaker=gold_speakers[0] if gold_speakers else None,
                    )
                elif mode == "soft":
                    ret_config = self.config.to_retrieval_config(
                        soft_speakers=gold_speakers,
                        target_speaker=gold_speakers[0] if gold_speakers else None,
                    )
                elif mode == "oracle":
                    ret_config = self.config.to_retrieval_config(
                        oracle_speakers=gold_speakers,
                    )
                else:
                    ret_config = self.config.to_retrieval_config()

                ret_result = await retriever.retrieve_with_config(
                    query=question,
                    user_id=user_id,
                    config=ret_config,
                )

                configured_budgets = {
                    "top_k": self.config.top_k,
                    "semantic_k": self.config.semantic_k,
                    "bm25_k": self.config.bm25_k,
                    "candidate_k": self.config.candidate_k,
                    "evaluation_k": self.config.evaluation_k,
                }

                query_eval_res = evaluate_retrieval_query(
                    question_id=q_id,
                    category=category,
                    gold_evidence_ids=gold_evidence,
                    retrieval_result=ret_result,
                    run_name=self.config.run_name,
                    configured_budgets=configured_budgets,
                )

                results.append(query_eval_res)

                if jsonl_file:
                    jsonl_file.write(query_eval_res.to_jsonl() + "\n")
                    jsonl_file.flush()

        finally:
            if jsonl_file:
                jsonl_file.close()

        aggregate = aggregate_results(results, turn_speaker_maps=turn_speaker_maps)

        if summary_output_path:
            sum_p = Path(summary_output_path)
            sum_p.parent.mkdir(parents=True, exist_ok=True)
            with open(sum_p, "w", encoding="utf-8") as f:
                json.dump(aggregate.to_dict(), f, indent=2)

        return results, aggregate
