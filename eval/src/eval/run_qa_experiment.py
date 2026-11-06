"""Command-line entry point for running controlled LoCoMo QA evaluation experiments."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

_repo_root = Path(__file__).resolve().parent.parent.parent.parent
env_path = _repo_root / ".env.development"
if env_path.exists():
    load_dotenv(env_path)

_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)

_paths_to_add = [
    str(_repo_root / "backend" / "packages" / "config" / "src"),
    str(_repo_root / "eval" / "src"),
    str(_repo_root / "backend" / "services" / "storage" / "src"),
    str(_repo_root / "backend" / "services" / "llm" / "src"),
    str(_repo_root / "backend" / "services" / "retrieval" / "src"),
    str(_repo_root / "backend" / "services" / "memory" / "src"),
]
for p in reversed(_paths_to_add):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


from config.settings import Settings
from eval.config import ExperimentConfig
from eval.locomo_loader import extract_qa_entries, load_locomo_dataset
from eval.metrics import extract_gold_evidence
from eval.models import AggregatedQAEvaluationResult, QAEvaluationResult
from eval.oracle import (
    oracle_speakers_from_evidence,
    resolve_pool_matched_gold_turns,
    resolve_pool_matched_turns,
    resolve_speakers,
)
from eval.qa_aggregation import aggregate_qa_results
from eval.qa_generator import DEFAULT_MODEL, generate_qa_answer
from eval.qa_metrics import calculate_adversarial_metrics, exact_match_score, token_f1_score
from llm.embeddings import get_embedding_service
from llm.generation.ollama import OllamaService
from retrieval.retriever import MemoryRetriever
from storage.qdrant import QdrantMemoryStore


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser for QA experiments."""
    parser = argparse.ArgumentParser(
        description="Run controlled LoCoMo QA evaluation experiment using retrieved memories and Ollama."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="default_qa_experiment",
        help="Identifier name for this QA experiment run.",
    )
    parser.add_argument(
        "--speaker-source",
        type=str,
        choices=["gold", "predicted", "wrong", "random", "pool_matched", "pool_matched_gold"],
        default="gold",
        help="Speaker source for hard/soft/oracle: gold (leaks; upper bound), predicted (query-only router), wrong/random (controls), pool_matched/pool_matched_gold (pool size controls).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["flat", "hard", "soft", "adaptive", "oracle", "adaptive_mixed", "recency"],
        default="flat",
        help="Retrieval mode strategy (default: flat).",
    )
    parser.add_argument(
        "--speaker-weight",
        type=float,
        default=0.1,
        help="Weight for speaker scoring in soft retrieval mode (default: 0.1).",
    )
    parser.add_argument(
        "--stratified-sample",
        type=int,
        default=None,
        help="Deterministic stratified subsample count across categories (e.g. 500).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed for stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Final top-K memories to use for QA generation (default: 10).",
    )
    parser.add_argument(
        "--semantic-k",
        type=int,
        default=100,
        help="Semantic vector search depth budget K (default: 100).",
    )
    parser.add_argument(
        "--bm25-k",
        type=int,
        default=100,
        help="BM25 lexical search depth budget K (default: 100).",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=100,
        help="Fused candidate pool budget K prior to reranking (default: 100).",
    )
    parser.add_argument(
        "--evaluation-k",
        type=int,
        default=100,
        help="Evaluation horizon depth K for metric calculation (default: 100).",
    )
    parser.add_argument(
        "--mixed-alpha",
        type=float,
        default=0.7,
        help="Fraction of candidate budget and top-K allocated to speaker ranking in adaptive_mixed mode (default: 0.7).",
    )
    parser.add_argument(
        "--mixed-strategy",
        type=str,
        choices=["standard", "cat5_hedged"],
        default="standard",
        help="Strategy variant for adaptive_mixed mode (default: standard).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to the first N questions.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of questions to evaluate concurrently (default: 1).",
    )
    parser.add_argument(
        "--output",
        "--output-dir",
        dest="output_dir",
        type=str,
        default="eval/results",
        help="Directory to write output JSONL logs and JSON summaries (default: eval/results).",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to LoCoMo JSON dataset.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Ollama model for QA generation (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--ollama-base-url",
        type=str,
        default=None,
        help="Ollama base URL override.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar during evaluation.",
    )
    return parser


def create_retriever_from_settings(
    settings: Settings | None = None,
    top_k: int = 10,
) -> MemoryRetriever:
    """Instantiate MemoryRetriever backed by Qdrant and configured embedding service."""
    if settings is None:
        settings = Settings()

    store = QdrantMemoryStore.from_settings(settings)
    embedding_service = get_embedding_service(settings)

    return MemoryRetriever(
        store=store,
        embedding_service=embedding_service,
        top_k=top_k,
    )


async def evaluate_single_qa_entry(
    entry: dict[str, Any],
    config: ExperimentConfig,
    retriever: MemoryRetriever,
    ollama_service: OllamaService,
    user_id_fn: Any = None,
) -> QAEvaluationResult:
    """Retrieve memories and generate QA answer for a single question entry."""
    q_id = entry.get("question_id", "unknown_q")
    category = int(entry.get("category", 1))
    question = entry.get("question", "")
    sample_id = entry.get("sample_id", "")
    gold_evidence = extract_gold_evidence(entry)
    turn_map = entry.get("turn_speaker_map", {})
    gold_speakers = oracle_speakers_from_evidence(gold_evidence, turn_map)

    if user_id_fn is not None:
        user_id = user_id_fn(entry)
    else:
        user_id = f"locomo_eval_{sample_id.replace('-', '_')}"

    mode = config.retrieval_mode
    cond_speakers = resolve_speakers(
        config.speaker_source, question, q_id, gold_speakers, turn_map, config.speaker_seed
    )
    allowed_turns: set[str] | None = None
    if config.speaker_source == "pool_matched":
        allowed_turns = resolve_pool_matched_turns(
            q_id, gold_speakers, turn_map, config.speaker_seed
        )
        ret_config = config.to_retrieval_config(allowed_turn_ids=allowed_turns)
    elif config.speaker_source == "pool_matched_gold":
        allowed_turns = resolve_pool_matched_gold_turns(
            q_id, gold_evidence, gold_speakers, turn_map, config.speaker_seed
        )
        ret_config = config.to_retrieval_config(allowed_turn_ids=allowed_turns)
    elif mode == "hard":
        ret_config = config.to_retrieval_config(hard_speakers=cond_speakers)
        if not cond_speakers:
            ret_config = dataclasses.replace(ret_config, mode="flat")
    elif mode == "soft":
        ret_config = config.to_retrieval_config(soft_speakers=cond_speakers)
    elif mode == "oracle":
        ret_config = config.to_retrieval_config(oracle_speakers=cond_speakers)
    else:
        ret_config = config.to_retrieval_config()

    ret_result = await retriever.retrieve_with_config(
        query=question,
        user_id=user_id,
        config=ret_config,
    )

    final_mems = ret_result.final_memories

    generated_answer, qa_latency_ms = await generate_qa_answer(
        question=question,
        memories=final_mems,
        ollama_service=ollama_service,
    )

    routing_mode = getattr(ret_result.routing_decision, "routing_mode", getattr(ret_result.routing_decision, "mode", None)) if ret_result.routing_decision else None
    routing_speakers = getattr(ret_result.routing_decision, "target_speakers", getattr(ret_result.routing_decision, "speakers", [])) if ret_result.routing_decision else []

    if category == 5:
        ref_answer = None
        adv_answer = entry.get("adversarial_answer")
        em = None
        f1 = None
        adv_match, adv_res = calculate_adversarial_metrics(generated_answer, adv_answer)
    else:
        ref_answer = str(entry.get("answer", ""))
        adv_answer = None
        em = exact_match_score(generated_answer, ref_answer)
        f1 = token_f1_score(generated_answer, ref_answer)
        adv_match = None
        adv_res = None

    return QAEvaluationResult(
        question_id=q_id,
        category=category,
        question=question,
        reference_answer=ref_answer,
        adversarial_answer=adv_answer,
        generated_answer=generated_answer,
        exact_match=em,
        token_f1=f1,
        adversarial_answer_match=adv_match,
        adversarial_resistance=adv_res,
        retrieved_memory_ids=[m.id for m in ret_result.memories],
        final_retrieved_memory_ids=[m.id for m in final_mems],
        gold_evidence_ids=gold_evidence,
        retrieval_mode=config.retrieval_mode,
        routing_mode=routing_mode,
        routing_speakers=routing_speakers,
        candidate_count=ret_result.candidate_count,
        retrieval_latency_ms=ret_result.latency_ms or 0.0,
        qa_latency_ms=qa_latency_ms,
        run_name=config.run_name,
    )


async def main_async(args_list: list[str] | None = None) -> int:
    """Asynchronous entry point for QA CLI runner."""
    parser = build_parser()
    args = parser.parse_args(args_list)

    if args.concurrency < 1:
        parser.error(f"--concurrency must be an integer >= 1, got {args.concurrency}")

    config = ExperimentConfig(
        run_name=args.run_name,
        retrieval_mode=args.mode,
        top_k=args.top_k,
        speaker_source=args.speaker_source,
        speaker_weight=args.speaker_weight,
        semantic_k=args.semantic_k,
        bm25_k=args.bm25_k,
        candidate_k=args.candidate_k,
        evaluation_k=args.evaluation_k,
        mixed_alpha=args.mixed_alpha,
        mixed_strategy=args.mixed_strategy,
    )

    print(f"Loading LoCoMo dataset from {args.dataset_path or 'default location'}...")
    dataset = load_locomo_dataset(args.dataset_path)
    qa_entries = extract_qa_entries(dataset, include_adversarial=True)

    if args.stratified_sample is not None and args.stratified_sample > 0:
        import random

        by_cat: dict[int, list[dict]] = {}
        for entry in qa_entries:
            by_cat.setdefault(entry.get("category", 1), []).append(entry)

        target = min(args.stratified_sample, len(qa_entries))
        sampled = []
        rng = random.Random(args.sample_seed)
        for cat in sorted(by_cat.keys()):
            cat_list = by_cat[cat]
            k = round(len(cat_list) * target / len(qa_entries))
            shuffled = list(cat_list)
            rng.shuffle(shuffled)
            sampled.extend(shuffled[:k])

        # Adjust for rounding difference to match exactly target
        if len(sampled) < target:
            existing_ids = {e["question_id"] for e in sampled}
            rem = [e for e in qa_entries if e["question_id"] not in existing_ids]
            sampled.extend(rem[: target - len(sampled)])
        elif len(sampled) > target:
            sampled = sampled[:target]

        qa_entries = sampled
        print(
            f"Applied --stratified-sample {args.stratified_sample} (seed={args.sample_seed}); "
            f"evaluating {len(qa_entries)} questions across categories {list(by_cat.keys())}."
        )

    if args.limit is not None and args.limit > 0:
        qa_entries = qa_entries[: args.limit]
        print(f"Applied --limit {args.limit}; evaluating {len(qa_entries)} question(s).")
    else:
        print(f"Loaded {len(qa_entries)} total QA entries.")

    if not qa_entries:
        print("ERROR: No QA entries to evaluate.", file=sys.stderr)
        return 1

    print("Initializing Qdrant memory store and Ollama service...")
    retriever = create_retriever_from_settings(top_k=config.top_k)
    ollama_service = OllamaService(
        base_url=args.ollama_base_url,
        model=args.model,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_output_path = output_dir / f"{config.run_name}.jsonl"
    summary_output_path = output_dir / f"{config.run_name}_summary.json"

    print(
        f"Starting QA evaluation run '{config.run_name}' "
        f"(mode={config.retrieval_mode}, top_k={config.top_k}, model={args.model}, concurrency={args.concurrency})..."
    )

    results: list[QAEvaluationResult] = []
    jsonl_file = open(jsonl_output_path, "w", encoding="utf-8")

    try:
        if args.concurrency == 1:
            for entry in tqdm(
                qa_entries,
                desc="QA Evaluation",
                unit="question",
                disable=args.no_progress,
            ):
                res = await evaluate_single_qa_entry(
                    entry=entry,
                    config=config,
                    retriever=retriever,
                    ollama_service=ollama_service,
                )
                results.append(res)
                jsonl_file.write(res.to_jsonl() + "\n")
                jsonl_file.flush()
        else:
            pbar = tqdm(
                total=len(qa_entries),
                desc="QA Evaluation",
                unit="question",
                disable=args.no_progress,
            )
            semaphore = asyncio.Semaphore(args.concurrency)

            async def _worker(entry: dict[str, Any]) -> QAEvaluationResult:
                async with semaphore:
                    try:
                        res = await evaluate_single_qa_entry(
                            entry=entry,
                            config=config,
                            retriever=retriever,
                            ollama_service=ollama_service,
                        )
                        return res
                    finally:
                        pbar.update(1)

            tasks = [asyncio.create_task(_worker(entry)) for entry in qa_entries]
            try:
                eval_outputs = await asyncio.gather(*tasks)
            finally:
                pbar.close()

            for res in eval_outputs:
                results.append(res)
                jsonl_file.write(res.to_jsonl() + "\n")
                jsonl_file.flush()
    finally:
        jsonl_file.close()

    aggregate = aggregate_qa_results(results)

    with open(summary_output_path, "w", encoding="utf-8") as f:
        json.dump(aggregate.to_dict(), f, indent=2)

    print("\n" + "=" * 60)
    print(f"QA EXPERIMENT SUMMARY: {aggregate.run_name}")
    print("=" * 60)
    print(f"Mode:               {config.retrieval_mode}")
    print(f"Total Queries:      {aggregate.total_queries}")
    if aggregate.overall_exact_match is not None:
        print(f"Overall EM:         {aggregate.overall_exact_match:.4f}")
    if aggregate.overall_token_f1 is not None:
        print(f"Overall Token F1:   {aggregate.overall_token_f1:.4f}")
    if aggregate.category_5_adversarial_answer_match is not None:
        print(f"Cat 5 Adv Match:    {aggregate.category_5_adversarial_answer_match:.4f}")
    if aggregate.category_5_adversarial_resistance is not None:
        print(f"Cat 5 Adv Resist:   {aggregate.category_5_adversarial_resistance:.4f}")
    print(f"Mean QA Latency:    {aggregate.mean_qa_latency_ms:.2f} ms")
    print(f"Median QA Latency:  {aggregate.median_qa_latency_ms:.2f} ms")
    print("-" * 60)
    print(f"Per-query JSONL:    {jsonl_output_path}")
    print(f"Summary JSON:       {summary_output_path}")
    print("=" * 60 + "\n")

    return 0


def main() -> None:
    """Synchronous entry point."""
    try:
        exit_code = asyncio.run(main_async())
        sys.exit(exit_code)
    except Exception as exc:
        print(f"ERROR: QA Experiment run failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
