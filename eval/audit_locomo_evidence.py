#!/usr/bin/env python3
"""Audit LoCoMo gold evidence annotations against actual conversation turns.

Identifies potential evidence annotation quality issues using deterministic token
normalization without LLM judges or modifying existing evaluation behavior.

Usage:
    python eval/audit_locomo_evidence.py
    python eval/audit_locomo_evidence.py --output eval/results/evidence_audit_report.json
"""

from __future__ import annotations

import argparse
import json
import re

from pathlib import Path
import sys
from typing import Any

_repo_root = Path(__file__).resolve().parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

sys.path.insert(0, str(_repo_root / "backend" / "packages" / "config" / "src"))

from eval.locomo_loader import CATEGORIES, load_locomo_dataset
from eval.oracle import _parse_dia_ids

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def normalize_and_tokenize(text: str) -> set[str]:
    """Deterministically tokenize and normalize text, filtering stop words.

    Args:
        text: Raw text string.

    Returns:
        Set of normalized alphanumeric token strings.
    """
    if not text:
        return set()
    words = re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())
    return {w for w in words if w not in STOP_WORDS and len(w) > 1}


def extract_turns_map(conversation: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract turn dictionary mapping dia_id to turn details.

    Args:
        conversation: LoCoMo conversation object.

    Returns:
        Dict mapping turn dia_id (e.g. 'D1:3') to turn dict ({dia_id, speaker, text, session}).
    """
    turns: dict[str, dict[str, Any]] = {}
    for key, value in conversation.items():
        if key.startswith("session_") and isinstance(value, list):
            for turn in value:
                if isinstance(turn, dict) and "dia_id" in turn:
                    dia_id = str(turn["dia_id"])
                    turns[dia_id] = {
                        "dia_id": dia_id,
                        "speaker": str(turn.get("speaker", "")),
                        "text": str(turn.get("text", "")),
                        "session": key,
                    }
    return turns


def calculate_lexical_overlap(
    ans_tokens: set[str], target_tokens: set[str]
) -> dict[str, Any]:
    """Calculate token overlap metrics between answer tokens and target tokens.

    Args:
        ans_tokens: Set of answer tokens.
        target_tokens: Set of candidate turn or evidence tokens.

    Returns:
        Dict with overlap_tokens, overlap_count, and containment ratio.
    """
    if not ans_tokens:
        return {"overlap_tokens": [], "overlap_count": 0, "containment": 0.0}

    overlap = ans_tokens & target_tokens
    containment = len(overlap) / len(ans_tokens)
    return {
        "overlap_tokens": sorted(overlap),
        "overlap_count": len(overlap),
        "containment": containment,
    }


def audit_single_qa_entry(
    qa_entry: dict[str, Any],
    turns_map: dict[str, dict[str, Any]],
    sample_id: str,
    q_index: int,
) -> dict[str, Any]:
    """Audit evidence quality for a single QA question.

    Args:
        qa_entry: Raw QA dict from LoCoMo dataset.
        turns_map: Dict of conversation turns for the current conversation.
        sample_id: Sample/conversation ID (e.g., 'conv-26').
        q_index: 1-based index of question in sample.

    Returns:
        Dict containing QA metadata, gold evidence text/overlap, and best non-gold turn overlap.
    """
    cat_id = int(qa_entry.get("category", 1))
    q_id = str(qa_entry.get("id") or f"{sample_id}_q{q_index}")
    question = str(qa_entry.get("question", ""))
    ref_answer = str(qa_entry.get("answer", ""))

    raw_evidence = qa_entry.get("evidence", [])
    if isinstance(raw_evidence, str):
        raw_evidence = [raw_evidence]
    parsed_gold_ids = _parse_dia_ids(raw_evidence)

    gold_turns_text = []
    for gid in parsed_gold_ids:
        if gid in turns_map:
            gold_turns_text.append(turns_map[gid]["text"])

    gold_evidence_text = " ".join(gold_turns_text)

    ans_tokens = normalize_and_tokenize(ref_answer)
    gold_tokens = normalize_and_tokenize(gold_evidence_text)

    gold_metrics = calculate_lexical_overlap(ans_tokens, gold_tokens)
    gold_containment = gold_metrics["containment"]

    best_other_dia_id = None
    best_other_speaker = None
    best_other_text = ""
    best_other_containment = 0.0
    best_other_overlap_tokens: list[str] = []

    parsed_gold_set = set(parsed_gold_ids)

    if ans_tokens:
        for dia_id, turn in turns_map.items():
            if dia_id in parsed_gold_set:
                continue

            t_tokens = normalize_and_tokenize(turn["text"])
            metrics = calculate_lexical_overlap(ans_tokens, t_tokens)
            cont = metrics["containment"]

            if cont > best_other_containment:
                best_other_containment = cont
                best_other_dia_id = dia_id
                best_other_speaker = turn["speaker"]
                best_other_text = turn["text"]
                best_other_overlap_tokens = metrics["overlap_tokens"]

    is_zero_gold_overlap = bool(ans_tokens) and (gold_containment == 0.0)
    is_weak_gold_overlap = bool(ans_tokens) and (gold_containment < 0.25)
    has_stronger_other_turn = bool(ans_tokens) and (
        best_other_containment > gold_containment and best_other_containment > 0.0
    )

    mismatch_score = (
        (best_other_containment - gold_containment) if has_stronger_other_turn else 0.0
    )

    return {
        "question_id": q_id,
        "sample_id": sample_id,
        "category": cat_id,
        "category_label": CATEGORIES.get(cat_id, f"Category_{cat_id}"),
        "question": question,
        "reference_answer": ref_answer,
        "gold_evidence_ids": parsed_gold_ids,
        "gold_evidence_text": gold_evidence_text,
        "answer_token_count": len(ans_tokens),
        "gold_overlap_tokens": gold_metrics["overlap_tokens"],
        "gold_overlap_count": gold_metrics["overlap_count"],
        "gold_containment": gold_containment,
        "best_other_dia_id": best_other_dia_id,
        "best_other_speaker": best_other_speaker,
        "best_other_text": best_other_text,
        "best_other_containment": best_other_containment,
        "best_other_overlap_tokens": best_other_overlap_tokens,
        "is_zero_gold_overlap": is_zero_gold_overlap,
        "is_weak_gold_overlap": is_weak_gold_overlap,
        "has_stronger_other_turn": has_stronger_other_turn,
        "mismatch_score": mismatch_score,
    }


def compute_aggregate_statistics(
    audit_results: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute overall and per-category summary metrics from audit results.

    Args:
        audit_results: List of QA audit dictionaries.

    Returns:
        Dict of aggregate statistics including category breakdown and top 20 mismatches.
    """
    total_questions = len(audit_results)
    evaluatable = [r for r in audit_results if r["answer_token_count"] > 0]
    n_eval = len(evaluatable)

    n_zero = sum(1 for r in evaluatable if r["is_zero_gold_overlap"])
    n_weak = sum(1 for r in evaluatable if r["is_weak_gold_overlap"])
    n_stronger_other = sum(1 for r in evaluatable if r["has_stronger_other_turn"])

    cat_breakdown: dict[str, dict[str, Any]] = {}
    for cat_id, cat_label in sorted(CATEGORIES.items()):
        cat_items = [r for r in audit_results if r["category"] == cat_id]
        cat_eval = [r for r in cat_items if r["answer_token_count"] > 0]
        c_tot = len(cat_items)
        c_eval_tot = len(cat_eval)

        c_zero = sum(1 for r in cat_eval if r["is_zero_gold_overlap"])
        c_weak = sum(1 for r in cat_eval if r["is_weak_gold_overlap"])
        c_stronger = sum(1 for r in cat_eval if r["has_stronger_other_turn"])

        cat_breakdown[str(cat_id)] = {
            "category_id": cat_id,
            "label": cat_label,
            "total_questions": c_tot,
            "evaluated_questions": c_eval_tot,
            "zero_gold_overlap": c_zero,
            "weak_gold_overlap": c_weak,
            "stronger_other_turn": c_stronger,
            "pct_weak_gold_overlap": (c_weak / c_eval_tot) if c_eval_tot > 0 else 0.0,
            "pct_stronger_other_turn": (c_stronger / c_eval_tot) if c_eval_tot > 0 else 0.0,
        }

    sorted_mismatches = sorted(
        evaluatable,
        key=lambda r: (r["mismatch_score"], r["best_other_containment"]),
        reverse=True,
    )
    top_20_mismatches = sorted_mismatches[:20]

    return {
        "total_questions": total_questions,
        "evaluated_questions_with_answers": n_eval,
        "zero_gold_overlap_count": n_zero,
        "weak_gold_overlap_count": n_weak,
        "stronger_other_turn_count": n_stronger_other,
        "pct_weak_gold_overlap": (n_weak / n_eval) if n_eval > 0 else 0.0,
        "pct_stronger_other_turn": (n_stronger_other / n_eval) if n_eval > 0 else 0.0,
        "category_breakdown": cat_breakdown,
        "top_20_mismatches": top_20_mismatches,
        "audit_results": audit_results,
    }


def format_audit_summary_report(stats: dict[str, Any]) -> str:
    """Format aggregate statistics into a clean readable text summary report."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("LoCoMo Gold Evidence Annotation Audit Summary")
    lines.append("=" * 80)
    lines.append(f"Total Questions in Dataset:            {stats['total_questions']}")
    lines.append(f"Questions Evaluated (With Answers):    {stats['evaluated_questions_with_answers']}")
    lines.append(f"Questions with Zero Gold Overlap:      {stats['zero_gold_overlap_count']} ({stats['zero_gold_overlap_count'] / stats['evaluated_questions_with_answers']:.1%})")
    lines.append(f"Questions with Weak Gold Overlap (<25%): {stats['weak_gold_overlap_count']} ({stats['pct_weak_gold_overlap']:.1%})")
    lines.append(f"Questions with Stronger Non-Gold Turn: {stats['stronger_other_turn_count']} ({stats['pct_stronger_other_turn']:.1%})")
    lines.append("-" * 80)

    lines.append("\nBreakdown by Category:")
    lines.append(f"  {'Category':<16} | {'Total':<6} | {'Zero Overlap':<12} | {'Weak Overlap':<12} | {'Stronger Non-Gold':<18}")
    lines.append("  " + "-" * 74)

    for cat_key, cat in stats["category_breakdown"].items():
        c_label = cat["label"]
        c_tot = cat["evaluated_questions"]
        c_zero = cat["zero_gold_overlap"]
        c_weak = cat["weak_gold_overlap"]
        c_stronger = cat["stronger_other_turn"]
        lines.append(f"  {c_label:<16} | {c_tot:<6} | {c_zero:<12} | {c_weak:<12} | {c_stronger:<18}")

    lines.append("\n" + "=" * 80)
    lines.append("Top 20 Strongest Suspected Annotation Mismatches")
    lines.append("=" * 80)

    for idx, m in enumerate(stats["top_20_mismatches"], start=1):
        lines.append(f"\n#{idx:2d} | Question ID: {m['question_id']} (Cat {m['category']}: {m['category_label']})")
        lines.append(f"     Question:  {m['question']}")
        lines.append(f"     Answer:    {m['reference_answer']}")
        lines.append(f"     Gold IDs:  {m['gold_evidence_ids']} (Containment: {m['gold_containment']:.2f})")
        lines.append(f"     Gold Text: {m['gold_evidence_text']}")
        lines.append(f"     Best Other Turn ({m['best_other_dia_id']} - {m['best_other_speaker']}) [Containment: {m['best_other_containment']:.2f}]:")
        lines.append(f"     Other Text: {m['best_other_text']}")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for audit script."""
    parser = argparse.ArgumentParser(
        description="Audit LoCoMo gold evidence annotations against actual conversation turns."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to locomo dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval/results/evidence_audit_report.json",
        help="Path to write audit output JSON summary.",
    )
    return parser.parse_args()


def main() -> None:
    """Synchronous entry point for evidence audit script."""
    args = parse_args()

    print("Loading LoCoMo dataset...")
    dataset = load_locomo_dataset(args.dataset_path)

    audit_results: list[dict[str, Any]] = []

    for sample in dataset:
        sample_id = str(sample.get("sample_id", "unknown"))
        conversation = sample.get("conversation", {})
        turns_map = extract_turns_map(conversation)

        qa_list = sample.get("qa", [])
        for q_idx, qa in enumerate(qa_list, start=1):
            res = audit_single_qa_entry(
                qa_entry=qa,
                turns_map=turns_map,
                sample_id=sample_id,
                q_index=q_idx,
            )
            audit_results.append(res)

    stats = compute_aggregate_statistics(audit_results)
    report_text = format_audit_summary_report(stats)

    print("\n" + report_text + "\n")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Full audit report JSON saved to {output_path}")


if __name__ == "__main__":
    main()
