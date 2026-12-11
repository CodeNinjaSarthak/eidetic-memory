"""Experiment runner executing retrieval evaluation queries and logging results."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from retrieval.speaker_router import RoutingDecision

from .aggregation import aggregate_results
from .config import ExperimentConfig
from .metrics import evaluate_retrieval_query, extract_gold_evidence
from .models import AggregatedEvaluationResult, RetrievalEvaluationResult
from .oracle import (
    oracle_speakers_from_evidence,
    resolve_pool_matched_gold_turns,
    resolve_pool_matched_turns,
    resolve_speakers,
)

if TYPE_CHECKING:
    from retrieval.retriever import MemoryRetriever


class ExperimentRunner:
    """Orchestrates evaluation across a set of questions for a given ExperimentConfig."""

    def __init__(
        self,
        config: ExperimentConfig,
        show_progress: bool = True,
        concurrency: int = 1,
    ) -> None:
        if concurrency < 1:
            raise ValueError(f"concurrency must be >= 1, got {concurrency}")
        self.config = config
        self.show_progress = show_progress
        self.concurrency = concurrency

    async def _evaluate_single_entry(
        self,
        entry: dict[str, Any],
        retriever: MemoryRetriever,
        user_id_fn: Any = None,
    ) -> tuple[str, dict[str, str], RetrievalEvaluationResult]:
        """Evaluate a single QA entry independently."""
        q_id = entry.get("question_id", "unknown_q")
        category = entry.get("category", 1)
        question = entry.get("question", "")
        sample_id = entry.get("sample_id", "")
        gold_evidence = extract_gold_evidence(entry)
        turn_map = entry.get("turn_speaker_map", {})

        gold_speakers = oracle_speakers_from_evidence(gold_evidence, turn_map)

        if user_id_fn is not None:
            user_id = user_id_fn(entry)
        else:
            user_id = f"locomo_eval_{sample_id.replace('-', '_')}"

        mode = self.config.retrieval_mode
        cond_speakers = resolve_speakers(
            self.config.speaker_source, question, q_id, gold_speakers, turn_map,
            self.config.speaker_seed,
        )

        allowed_turns: set[str] | None = None
        if self.config.speaker_source == "pool_matched":
            allowed_turns = resolve_pool_matched_turns(
                q_id, gold_speakers, turn_map, self.config.speaker_seed
            )
            ret_config = self.config.to_retrieval_config(allowed_turn_ids=allowed_turns)
        elif self.config.speaker_source == "pool_matched_gold":
            allowed_turns = resolve_pool_matched_gold_turns(
                q_id, gold_evidence, gold_speakers, turn_map, self.config.speaker_seed
            )
            ret_config = self.config.to_retrieval_config(allowed_turn_ids=allowed_turns)
        elif mode == "hard":
            ret_config = self.config.to_retrieval_config(hard_speakers=cond_speakers)
            if not cond_speakers:
                # No predicted speaker: fall back to unrestricted retrieval.
                ret_config = dataclasses.replace(ret_config, mode="flat")
        elif mode == "soft":
            ret_config = self.config.to_retrieval_config(soft_speakers=cond_speakers)
        elif mode == "oracle":
            ret_config = self.config.to_retrieval_config(oracle_speakers=cond_speakers)
        else:
            ret_config = self.config.to_retrieval_config()

        ret_result = await retriever.retrieve_with_config(
            query=question,
            user_id=user_id,
            config=ret_config,
        )

        if ret_result.routing_decision is None:
            if self.config.speaker_source == "predicted":
                ret_result.routing_decision = RoutingDecision(
                    mode="speaker" if cond_speakers else "global",
                    speakers=cond_speakers,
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

        return q_id, turn_map, query_eval_res

    async def run_evaluation(
        self,
        qa_entries: list[dict[str, Any]],
        retriever: MemoryRetriever,
        user_id_fn: Any = None,
        jsonl_output_path: str | Path | None = None,
        summary_output_path: str | Path | None = None,
        show_progress: bool | None = None,
    ) -> tuple[list[RetrievalEvaluationResult], AggregatedEvaluationResult]:
        """Execute evaluation over QA entries asynchronously.

        Args:
            qa_entries: List of extracted QA entry dicts.
            retriever: Configured MemoryRetriever instance.
            user_id_fn: Optional callable (qa_entry -> user_id str) to resolve Qdrant user ID.
            jsonl_output_path: Path to write per-query JSONL logs.
            summary_output_path: Path to write aggregate JSON summary.
            show_progress: Optional boolean override to enable/disable tqdm progress bar.

        Returns:
            Tuple of (list of per-query RetrievalEvaluationResults, AggregatedEvaluationResult).
        """
        results: list[RetrievalEvaluationResult] = []
        turn_speaker_maps: dict[str, dict[str, str]] = {}

        use_progress = self.show_progress if show_progress is None else show_progress

        jsonl_file = None
        if jsonl_output_path:
            out_p = Path(jsonl_output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            jsonl_file = open(out_p, "w", encoding="utf-8")

        try:
            if self.concurrency == 1:
                for entry in tqdm(
                    qa_entries,
                    desc="Evaluating",
                    unit="question",
                    disable=not use_progress,
                ):
                    q_id, turn_map, query_eval_res = await self._evaluate_single_entry(
                        entry=entry,
                        retriever=retriever,
                        user_id_fn=user_id_fn,
                    )
                    turn_speaker_maps[q_id] = turn_map
                    results.append(query_eval_res)

                    if jsonl_file:
                        jsonl_file.write(query_eval_res.to_jsonl() + "\n")
                        jsonl_file.flush()
            else:
                pbar = tqdm(
                    total=len(qa_entries),
                    desc="Evaluating",
                    unit="question",
                    disable=not use_progress,
                )
                semaphore = asyncio.Semaphore(self.concurrency)

                async def _worker(entry: dict[str, Any]) -> tuple[str, dict[str, str], RetrievalEvaluationResult]:
                    async with semaphore:
                        try:
                            res = await self._evaluate_single_entry(
                                entry=entry,
                                retriever=retriever,
                                user_id_fn=user_id_fn,
                            )
                            return res
                        finally:
                            pbar.update(1)

                tasks = [asyncio.create_task(_worker(entry)) for entry in qa_entries]
                try:
                    eval_outputs = await asyncio.gather(*tasks)
                finally:
                    pbar.close()

                for q_id, turn_map, query_eval_res in eval_outputs:
                    turn_speaker_maps[q_id] = turn_map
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

