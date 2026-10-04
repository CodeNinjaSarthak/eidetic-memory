#!/usr/bin/env python3
"""Retrieval-failure diagnostic script for LoCoMo evaluation.

Diagnoses why Oracle retrieval misses these three LoCoMo gold evidence turns:
- conv-26_q2 → D1:12
- conv-26_q4 → D2:8
- conv-26_q5 → D1:5

Evaluates 6 controlled configurations at depth 100 using existing MemoryRetriever
and RetrievalConfig without modifying existing retrieval or evaluation behavior.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

_repo_root = Path(__file__).resolve().parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

sys.path.insert(0, str(_repo_root / "backend" / "packages" / "config" / "src"))
sys.path.insert(0, str(_repo_root / "backend" / "services" / "storage" / "src"))
sys.path.insert(0, str(_repo_root / "backend" / "services" / "llm" / "src"))
sys.path.insert(0, str(_repo_root / "backend" / "services" / "retrieval" / "src"))

from config.settings import Settings
from eval.locomo_loader import extract_qa_entries, load_locomo_dataset
from eval.oracle import oracle_speakers_from_evidence
from llm.embeddings import get_embedding_service
from retrieval.config import RetrievalConfig
from retrieval.retriever import MemoryRetriever
from storage.models import MemoryFact
from storage.qdrant import QdrantMemoryStore

TARGET_QUESTIONS = ["conv-26_q2", "conv-26_q4", "conv-26_q5"]
EVALUATION_DEPTH = 100


def get_fact_dia_id(fact: MemoryFact) -> str | None:
    """Extract dia_id turn identifier from a MemoryFact."""
    if isinstance(fact.metadata, dict) and fact.metadata.get("dia_id"):
        return str(fact.metadata["dia_id"])
    if fact.source_message_ids:
        return str(fact.source_message_ids[0])
    if isinstance(fact.metadata, dict) and fact.metadata.get("source_message_ids"):
        ids = fact.metadata["source_message_ids"]
        if isinstance(ids, list) and ids:
            return str(ids[0])
    return None


def get_fact_speaker(fact: MemoryFact) -> str | None:
    """Extract speaker name from a MemoryFact."""
    if isinstance(fact.metadata, dict):
        return fact.metadata.get("speaker")
    return None


def find_gold_evidence_rank(
    memories: list[MemoryFact], gold_dia_id: str
) -> int | None:
    """Find 1-indexed rank of gold evidence turn in retrieved memories list, or None."""
    for idx, fact in enumerate(memories):
        dia_id = get_fact_dia_id(fact)
        if dia_id == gold_dia_id:
            return idx + 1
    return None


def check_gold_hits(rank: int | None) -> dict[int, bool]:
    """Check if rank falls within standard top-K thresholds (10, 20, 50, 100)."""
    return {
        10: bool(rank and rank <= 10),
        20: bool(rank and rank <= 20),
        50: bool(rank and rank <= 50),
        100: bool(rank and rank <= 100),
    }


def format_diagnostic_report(diag: dict[str, Any]) -> str:
    """Format diagnostic result dictionary into standard text report."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append(f"Question ID: {diag['question_id']}")
    lines.append(f"Question: {diag['question']}")
    lines.append(f"Gold Evidence dia_id: {diag['gold_evidence_dia_id']}")
    lines.append(f"Target Speaker: {diag['target_speaker']}")
    lines.append(f"Configuration: {diag['config_name']}")
    lines.append("-" * 80)
    lines.append(f"Candidate Count: {diag['candidate_count']}")

    rank_str = str(diag["gold_rank"]) if diag["gold_rank"] is not None else "NOT FOUND"
    lines.append(f"Gold Exact Rank: {rank_str}")

    hits = diag["hits"]
    lines.append(
        f"Gold in Top 10: {hits[10]} | Top 20: {hits[20]} | Top 50: {hits[50]} | Top 100: {hits[100]}"
    )
    lines.append("")
    lines.append("Top 10 Results:")

    for item in diag["top_10_results"]:
        r = item["rank"]
        dia = item["dia_id"] or "N/A"
        spk = item["speaker"] or "N/A"
        score = item["score"]
        sem_score = item.get("semantic_score")
        bm25_score = item.get("bm25_score")

        score_parts = [f"fused_score: {score:.4f}"]
        if sem_score is not None:
            score_parts.append(f"sem_score: {sem_score:.4f}")
        if bm25_score is not None:
            score_parts.append(f"bm25_score: {bm25_score:.4f}")
        score_info = " | ".join(score_parts)

        lines.append(f"  #{r:2d} | dia_id: {dia:<6} | speaker: {spk:<8} | {score_info}")
        lines.append(f"      Content: {item['content']}")

    return "\n".join(lines)


async def run_diagnostics_for_question(
    entry: dict[str, Any],
    retriever: MemoryRetriever,
    user_id: str,
    depth: int = EVALUATION_DEPTH,
) -> list[dict[str, Any]]:
    """Run all 6 controlled configurations for a single QA entry."""
    q_id = entry["question_id"]
    question = entry["question"]
    gold_evidence_ids = entry["gold_evidence_ids"]
    gold_dia_id = gold_evidence_ids[0] if gold_evidence_ids else ""
    turn_map = entry.get("turn_speaker_map", {})
    gold_speakers = oracle_speakers_from_evidence(gold_evidence_ids, turn_map)
    target_speaker = gold_speakers[0] if gold_speakers else ""

    configurations: list[tuple[str, RetrievalConfig]] = [
        (
            "1. semantic-only",
            RetrievalConfig(
                mode="flat",
                semantic_weight=1.0,
                bm25_weight=0.0,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
        (
            "2. BM25-only",
            RetrievalConfig(
                mode="flat",
                semantic_weight=0.0,
                bm25_weight=1.0,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
        (
            "3. semantic+BM25 50/50",
            RetrievalConfig(
                mode="flat",
                semantic_weight=0.5,
                bm25_weight=0.5,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
        (
            "4. Oracle speaker + semantic-only",
            RetrievalConfig(
                mode="oracle",
                oracle_speakers=[target_speaker] if target_speaker else None,
                semantic_weight=1.0,
                bm25_weight=0.0,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
        (
            "5. Oracle speaker + BM25-only",
            RetrievalConfig(
                mode="oracle",
                oracle_speakers=[target_speaker] if target_speaker else None,
                semantic_weight=0.0,
                bm25_weight=1.0,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
        (
            "6. Oracle speaker + semantic+BM25 50/50",
            RetrievalConfig(
                mode="oracle",
                oracle_speakers=[target_speaker] if target_speaker else None,
                semantic_weight=0.5,
                bm25_weight=0.5,
                top_k=depth,
                candidate_k=depth,
                evaluation_k=depth,
            ),
        ),
    ]

    results: list[dict[str, Any]] = []

    for config_name, config in configurations:
        res = await retriever.retrieve_with_config(
            query=question, user_id=user_id, config=config
        )
        memories = res.final_memories
        rank = find_gold_evidence_rank(memories, gold_dia_id)
        hits = check_gold_hits(rank)

        top_10_results = []
        for idx, fact in enumerate(memories[:10]):
            score = (
                res.fused_scores.get(fact.id)
                if res.fused_scores
                else (res.pre_rerank_scores.get(fact.id) if res.pre_rerank_scores else 0.0)
            )
            sem_score = res.semantic_scores.get(fact.id) if res.semantic_scores else None
            bm25_score = res.bm25_scores.get(fact.id) if res.bm25_scores else None

            top_10_results.append(
                {
                    "rank": idx + 1,
                    "dia_id": get_fact_dia_id(fact),
                    "speaker": get_fact_speaker(fact),
                    "content": fact.content,
                    "score": score or 0.0,
                    "semantic_score": sem_score,
                    "bm25_score": bm25_score,
                }
            )

        diag_data = {
            "question_id": q_id,
            "question": question,
            "gold_evidence_dia_id": gold_dia_id,
            "target_speaker": target_speaker,
            "config_name": config_name,
            "candidate_count": res.candidate_count,
            "gold_rank": rank,
            "hits": hits,
            "top_10_results": top_10_results,
        }
        results.append(diag_data)

    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for retrieval failure diagnostic."""
    parser = argparse.ArgumentParser(
        description="Diagnose why Oracle retrieval misses LoCoMo gold evidence turns."
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="locomo_eval",
        help="Qdrant collection name (default: locomo_eval).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=EVALUATION_DEPTH,
        help=f"Evaluation depth (default: {EVALUATION_DEPTH}).",
    )
    parser.add_argument(
        "--questions",
        nargs="+",
        default=TARGET_QUESTIONS,
        help=f"Question IDs to diagnose (default: {' '.join(TARGET_QUESTIONS)}).",
    )
    return parser.parse_args()


async def main_async() -> None:
    """Async main routine executing diagnostics across all target questions."""
    args = parse_args()

    env_path = _repo_root / ".env.development"
    if env_path.exists():
        load_dotenv(env_path)

    settings = Settings()

    store = QdrantMemoryStore(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key
        else None,
        collection_name=args.collection,
        embedding_dimension=settings.embedding_dimension,
    )
    embedding_service = get_embedding_service(settings)
    retriever = MemoryRetriever(
        store=store, embedding_service=embedding_service, top_k=args.depth
    )

    dataset = load_locomo_dataset()
    qa_entries = extract_qa_entries(dataset)

    target_set = set(args.questions)
    target_entries = [e for e in qa_entries if e["question_id"] in target_set]

    if not target_entries:
        print(f"ERROR: None of target question IDs {args.questions} found in dataset.")
        sys.exit(1)

    print(f"Loaded {len(target_entries)} question(s) for diagnostic analysis.\n")

    for entry in target_entries:
        sample_id = entry["sample_id"]
        user_id = f"locomo_eval_{sample_id.replace('-', '_')}"
        diag_results = await run_diagnostics_for_question(
            entry=entry,
            retriever=retriever,
            user_id=user_id,
            depth=args.depth,
        )

        for diag in diag_results:
            report_str = format_diagnostic_report(diag)
            print(report_str)
            print()


def main() -> None:
    """Synchronous CLI entry point."""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
