"""Command-line entry point for running controlled LoCoMo retrieval evaluation experiments."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.embeddings.base import AbstractEmbeddingService

# Ensure project paths are in sys.path when invoked directly or via python -m
from dotenv import load_dotenv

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
from eval.runner import ExperimentRunner
from llm.embeddings import get_embedding_service
from retrieval.retriever import MemoryRetriever
from storage.qdrant import QdrantMemoryStore


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser for retrieval experiments."""
    parser = argparse.ArgumentParser(
        description="Run controlled LoCoMo retrieval evaluation experiment."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="default_experiment",
        help="Identifier name for this experiment run.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["flat", "hard", "soft", "adaptive", "oracle", "adaptive_mixed", "recency"],
        default="flat",
        help="Retrieval mode strategy (default: flat).",
    )
    parser.add_argument(
        "--semantic-k",
        type=int,
        default=None,
        help="Semantic vector search depth budget K.",
    )
    parser.add_argument(
        "--bm25-k",
        type=int,
        default=None,
        help="BM25 lexical search depth budget K.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Fused candidate pool budget K prior to reranking.",
    )
    parser.add_argument(
        "--evaluation-k",
        type=int,
        default=None,
        help="Evaluation horizon depth K for metric calculation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Final top-K memories returned (default: 10).",
    )
    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=0.5,
        help="Weight for semantic vector branch (default: 0.5).",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=0.5,
        help="Weight for BM25 lexical branch (default: 0.5).",
    )
    parser.add_argument(
        "--temporal-weight",
        type=float,
        default=0.0,
        help="Weight for temporal decay scoring (default: 0.0).",
    )
    parser.add_argument(
        "--speaker-source",
        type=str,
        choices=["gold", "predicted", "wrong", "random", "pool_matched", "pool_matched_gold"],
        default="gold",
        help="Speaker source for hard/soft/oracle: gold (leaks; upper bound), predicted (query-only router), wrong/random (controls), pool_matched/pool_matched_gold (pool size controls).",
    )
    parser.add_argument(
        "--speaker-seed",
        type=int,
        default=0,
        help="Seed for --speaker-source random/pool_matched (default: 0).",
    )
    parser.add_argument(
        "--speaker-weight",
        type=float,
        default=0.0,
        help="Weight for soft speaker relevance scoring (default: 0.0).",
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
        "--reranker",
        type=str,
        choices=["on", "off"],
        default="off",
        help="Enable ('on') or disable ('off') cross-encoder reranking (default: off).",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Cross-encoder reranker model name override.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to LoCoMo JSON dataset (defaults to eval/data/locomo10.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval/results",
        help="Directory to write output JSONL logs and JSON summaries (default: eval/results).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to the first N questions (useful for smoke testing).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar during evaluation.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of questions to evaluate concurrently (default: 1).",
    )
    return parser


def parse_args_to_config(args_list: list[str] | None = None) -> tuple[ExperimentConfig, argparse.Namespace]:
    """Parse CLI arguments into an ExperimentConfig and raw Namespace."""
    parser = build_parser()
    args = parser.parse_args(args_list)
    if args.concurrency < 1:
        parser.error(f"--concurrency must be an integer >= 1, got {args.concurrency}")

    config = ExperimentConfig(
        run_name=args.run_name,
        retrieval_mode=args.mode,
        semantic_k=args.semantic_k,
        bm25_k=args.bm25_k,
        candidate_k=args.candidate_k,
        evaluation_k=args.evaluation_k,
        top_k=args.top_k,
        semantic_weight=args.semantic_weight,
        bm25_weight=args.bm25_weight,
        temporal_weight=args.temporal_weight,
        speaker_weight=args.speaker_weight,
        speaker_source=args.speaker_source,
        speaker_seed=args.speaker_seed,
        mixed_alpha=args.mixed_alpha,
        mixed_strategy=args.mixed_strategy,
        use_reranker=(args.reranker.lower() == "on"),
        reranker_model_name=args.reranker_model,
    )
    return config, args


def create_retriever_from_settings(
    settings: Settings | None = None,
    top_k: int = 10,
    embedding_service: AbstractEmbeddingService | None = None,
) -> MemoryRetriever:
    """Instantiate MemoryRetriever backed by Qdrant and configured embedding service."""
    if settings is None:
        settings = Settings()

    store = QdrantMemoryStore.from_settings(settings)

    if embedding_service is None:
        embedding_service = get_embedding_service(settings)

    return MemoryRetriever(
        store=store,
        embedding_service=embedding_service,
        top_k=top_k,
    )


async def main_async(args_list: list[str] | None = None) -> int:
    """Asynchronous entry point for CLI runner."""
    config, args = parse_args_to_config(args_list)

    print(f"Loading LoCoMo dataset from {args.dataset_path or 'default location'}...")
    dataset = load_locomo_dataset(args.dataset_path)
    qa_entries = extract_qa_entries(dataset)

    if args.limit is not None and args.limit > 0:
        qa_entries = qa_entries[: args.limit]
        print(f"Applied --limit {args.limit}; evaluating {len(qa_entries)} question(s).")
    else:
        print(f"Loaded {len(qa_entries)} total QA entries.")

    if not qa_entries:
        print("ERROR: No QA entries to evaluate.", file=sys.stderr)
        return 1

    print("Initializing Qdrant memory store and embedding service...")
    retriever = create_retriever_from_settings(top_k=config.top_k)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_output_path = output_dir / f"{config.run_name}.jsonl"
    summary_output_path = output_dir / f"{config.run_name}_summary.json"

    print(f"Starting evaluation run '{config.run_name}' (mode={config.retrieval_mode}, concurrency={args.concurrency})...")
    runner = ExperimentRunner(
        config,
        show_progress=not args.no_progress,
        concurrency=args.concurrency,
    )

    results, aggregate = await runner.run_evaluation(
        qa_entries=qa_entries,
        retriever=retriever,
        jsonl_output_path=jsonl_output_path,
        summary_output_path=summary_output_path,
    )

    print("\n" + "=" * 60)
    print(f"EXPERIMENT SUMMARY: {aggregate.run_name}")
    print("=" * 60)
    print(f"Mode:               {config.retrieval_mode}")
    print(f"Reranker:           {'on' if config.use_reranker else 'off'}")
    print(f"Total Queries:      {aggregate.total_queries}")
    print(f"Usable Gold:        {aggregate.usable_gold_queries}")
    if aggregate.mean_recall_at_5 is not None:
        print(f"Mean Recall@5:      {aggregate.mean_recall_at_5:.4f}")
    if aggregate.mean_recall_at_10 is not None:
        print(f"Mean Recall@10:     {aggregate.mean_recall_at_10:.4f}")
    if aggregate.mean_evidence_coverage_at_10 is not None:
        print(f"Mean Coverage@10:   {aggregate.mean_evidence_coverage_at_10:.4f}")
    if aggregate.mean_mrr is not None:
        print(f"Mean MRR:           {aggregate.mean_mrr:.4f}")
    print(f"Mean Latency:       {aggregate.mean_latency_ms:.2f} ms")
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
        import traceback
        traceback.print_exc()
        print(f"ERROR: Experiment run failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
