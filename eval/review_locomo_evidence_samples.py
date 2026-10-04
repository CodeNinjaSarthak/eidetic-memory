#!/usr/bin/env python3
"""Generate a deterministic stratified review set from evidence_audit_report.json for manual inspection.

Selects suspected annotation-mismatch cases across Categories 1-4 from LoCoMo evidence audit results,
stratified by category, and formats them into JSON and Markdown review files.

Usage:
    python eval/review_locomo_evidence_samples.py
    python eval/review_locomo_evidence_samples.py --seed 42 --samples-per-category 25
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Any

_repo_root = Path(__file__).resolve().parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)

CATEGORIES_MAP = {
    1: "Single-hop",
    2: "Temporal",
    3: "Multi-hop",
    4: "Open-domain",
}


def load_audit_report(report_path: str | Path) -> dict[str, Any]:
    """Load audit report JSON file.

    Args:
        report_path: Path to audit report JSON file.

    Returns:
        Loaded dictionary containing audit statistics and entries.
    """
    p = Path(report_path)
    if not p.exists():
        raise FileNotFoundError(f"Audit report file not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def extract_audit_entries(audit_data: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract raw audit result entries from loaded report data.

    Args:
        audit_data: Dict loaded from report file or list of audit entries.

    Returns:
        List of single-QA audit dictionaries.
    """
    if isinstance(audit_data, list):
        return audit_data

    if isinstance(audit_data, dict):
        if "audit_results" in audit_data and isinstance(audit_data["audit_results"], list):
            return audit_data["audit_results"]
        if "all_results" in audit_data and isinstance(audit_data["all_results"], list):
            return audit_data["all_results"]
        if "top_20_mismatches" in audit_data and isinstance(audit_data["top_20_mismatches"], list):
            return audit_data["top_20_mismatches"]

    return []


def format_case_for_output(raw_case: dict[str, Any]) -> dict[str, Any]:
    """Format single audit entry into clean review output dict.

    Args:
        raw_case: Raw audit entry dictionary.

    Returns:
        Structured review case dict with standardized fields.
    """
    cat_id = int(raw_case.get("category", 1))
    cat_label = raw_case.get("category_label") or CATEGORIES_MAP.get(cat_id, f"Category_{cat_id}")

    return {
        "question_id": str(raw_case.get("question_id", "")),
        "sample_id": str(raw_case.get("sample_id", "")),
        "category": cat_id,
        "category_label": str(cat_label),
        "question": str(raw_case.get("question", "")),
        "reference_answer": str(raw_case.get("reference_answer", "")),
        "gold_evidence_ids": raw_case.get("gold_evidence_ids", []),
        "gold_evidence_text": str(raw_case.get("gold_evidence_text", "")),
        "best_non_gold_evidence_id": raw_case.get("best_other_dia_id"),
        "best_non_gold_evidence_speaker": raw_case.get("best_other_speaker"),
        "best_non_gold_evidence_text": str(raw_case.get("best_other_text", "")),
        "lexical_overlap_scores": {
            "gold_containment": float(raw_case.get("gold_containment", 0.0)),
            "gold_overlap_tokens": raw_case.get("gold_overlap_tokens", []),
            "gold_overlap_count": int(raw_case.get("gold_overlap_count", 0)),
            "best_other_containment": float(raw_case.get("best_other_containment", 0.0)),
            "best_other_overlap_tokens": raw_case.get("best_other_overlap_tokens", []),
            "mismatch_score": float(raw_case.get("mismatch_score", 0.0)),
            "is_zero_gold_overlap": bool(raw_case.get("is_zero_gold_overlap", False)),
            "is_weak_gold_overlap": bool(raw_case.get("is_weak_gold_overlap", False)),
            "has_stronger_other_turn": bool(raw_case.get("has_stronger_other_turn", False)),
        },
    }


def select_stratified_samples(
    audit_data: dict[str, Any] | list[dict[str, Any]],
    target_categories: list[int] | None = None,
    samples_per_category: int = 25,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic stratified sample of suspected annotation mismatch cases.

    Prefers cases where gold evidence has zero lexical overlap with reference answer,
    or a non-gold turn has stronger lexical overlap.

    Args:
        audit_data: Report dictionary or list of audit entries.
        target_categories: List of category IDs to select (defaults to [1, 2, 3, 4]).
        samples_per_category: Target number of samples per category (default 25).
        seed: Integer random seed for deterministic sampling.

    Returns:
        List of formatted review case dictionaries.
    """
    if target_categories is None:
        target_categories = [1, 2, 3, 4]

    entries = extract_audit_entries(audit_data)

    selected_cases: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()

    for cat_id in target_categories:
        # Filter candidates for this category that have answer tokens
        cat_candidates = [
            e
            for e in entries
            if int(e.get("category", 0)) == cat_id
            and (e.get("answer_token_count", 0) > 0 or bool(e.get("reference_answer")))
        ]

        # Primary preferred pool: zero gold overlap OR stronger non-gold turn
        primary_pool = [
            e
            for e in cat_candidates
            if bool(e.get("is_zero_gold_overlap")) or bool(e.get("has_stronger_other_turn"))
        ]

        # Secondary pool: other candidates in this category (weak overlap, etc.)
        secondary_pool = [e for e in cat_candidates if e not in primary_pool]

        # Sort pools deterministically by question_id before sampling
        primary_pool.sort(key=lambda x: str(x.get("question_id", "")))
        secondary_pool.sort(key=lambda x: str(x.get("question_id", "")))

        # Use category-specific RNG derived deterministically from main seed
        rng = random.Random(seed + cat_id * 10000)

        chosen_cat_entries: list[dict[str, Any]] = []

        if len(primary_pool) >= samples_per_category:
            chosen_cat_entries = rng.sample(primary_pool, samples_per_category)
        else:
            chosen_cat_entries = list(primary_pool)
            needed = samples_per_category - len(chosen_cat_entries)
            if needed > 0 and secondary_pool:
                secondary_sample_count = min(needed, len(secondary_pool))
                chosen_cat_entries.extend(rng.sample(secondary_pool, secondary_sample_count))

        # Format and append selected cases while guaranteeing no duplicate question_ids
        for raw in chosen_cat_entries:
            q_id = str(raw.get("question_id", ""))
            if q_id and q_id not in seen_question_ids:
                seen_question_ids.add(q_id)
                formatted = format_case_for_output(raw)
                selected_cases.append(formatted)

    return selected_cases


def generate_markdown_review(cases: list[dict[str, Any]], seed: int = 42) -> str:
    """Format review cases into a Markdown file with manual classification checkboxes.

    Args:
        cases: List of formatted review cases.
        seed: Random seed used for generation.

    Returns:
        Markdown string containing all formatted cases and classification checkboxes.
    """
    lines: list[str] = []
    lines.append("# LoCoMo Evidence Audit Manual Review Set")
    lines.append("")
    lines.append("## Metadata")
    lines.append(f"- **Total Cases**: {len(cases)}")
    lines.append(f"- **Random Seed**: `{seed}`")

    cat_counts: dict[int, int] = {}
    for c in cases:
        cat_id = c["category"]
        cat_counts[cat_id] = cat_counts.get(cat_id, 0) + 1

    lines.append("- **Category Breakdown**:")
    for cat_id in sorted(cat_counts.keys()):
        label = CATEGORIES_MAP.get(cat_id, f"Category {cat_id}")
        lines.append(f"  - Category {cat_id} ({label}): {cat_counts[cat_id]} cases")

    lines.append("")
    lines.append("---")
    lines.append("")

    # Group cases by category for clear readability
    for cat_id in [1, 2, 3, 4]:
        cat_cases = [c for c in cases if c["category"] == cat_id]
        if not cat_cases:
            continue

        cat_label = CATEGORIES_MAP.get(cat_id, f"Category {cat_id}")
        lines.append(f"## Category {cat_id}: {cat_label} ({len(cat_cases)} cases)")
        lines.append("")

        for idx, case in enumerate(cat_cases, start=1):
            q_id = case["question_id"]
            question = case["question"]
            ref_ans = case["reference_answer"]
            gold_ids = case["gold_evidence_ids"]
            gold_text = case["gold_evidence_text"]
            best_other_id = case["best_non_gold_evidence_id"] or "N/A"
            best_other_speaker = case["best_non_gold_evidence_speaker"] or "N/A"
            best_other_text = case["best_non_gold_evidence_text"] or "N/A"
            scores = case["lexical_overlap_scores"]

            lines.append(f"### Case {idx}: `{q_id}`")
            lines.append(f"- **Question ID**: `{q_id}`")
            lines.append(f"- **Category**: Category {cat_id} ({cat_label})")
            lines.append(f"- **Question**: {question}")
            lines.append(f"- **Reference Answer**: `{ref_ans}`")
            lines.append(f"- **Gold Evidence IDs**: `{gold_ids}`")
            lines.append(f"- **Gold Evidence Text**:")
            lines.append(f"  > {gold_text}")
            lines.append(f"- **Best Non-Gold Evidence ID**: `{best_other_id}` (Speaker: {best_other_speaker})")
            lines.append(f"- **Best Non-Gold Evidence Text**:")
            lines.append(f"  > {best_other_text}")
            lines.append("- **Lexical Overlap Scores**:")
            lines.append(f"  - Gold Containment: `{scores['gold_containment']:.2f}`")
            lines.append(f"  - Best Non-Gold Containment: `{scores['best_other_containment']:.2f}`")
            lines.append(f"  - Mismatch Score: `{scores['mismatch_score']:.2f}`")
            lines.append(f"  - Is Zero Gold Overlap: `{scores['is_zero_gold_overlap']}`")
            lines.append(f"  - Has Stronger Non-Gold Turn: `{scores['has_stronger_other_turn']}`")
            lines.append("- **Manual Classification**:")
            lines.append("  - [ ] Correct gold evidence")
            lines.append("  - [ ] Wrong gold evidence")
            lines.append("  - [ ] Ambiguous")
            lines.append("  - [ ] Multi-hop / reasoning")
            lines.append("")
            lines.append("---")
            lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for sample review generation."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic stratified review set from evidence_audit_report.json."
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="eval/results/evidence_audit_report.json",
        help="Path to evidence audit report JSON file.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="eval/results/locomo_evidence_manual_review.json",
        help="Output path for JSON review set.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="eval/results/locomo_evidence_manual_review.md",
        help="Output path for Markdown review file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--samples-per-category",
        type=int,
        default=25,
        help="Target number of samples per category (default 25).",
    )
    return parser.parse_args()


def main() -> None:
    """Main execution entry point."""
    args = parse_args()

    report_path = Path(args.report_path)
    print(f"Loading evidence audit report from {report_path}...")
    audit_data = load_audit_report(report_path)

    print(
        f"Selecting stratified review samples (categories 1-4, {args.samples_per_category} per category, seed={args.seed})..."
    )
    selected_cases = select_stratified_samples(
        audit_data=audit_data,
        target_categories=[1, 2, 3, 4],
        samples_per_category=args.samples_per_category,
        seed=args.seed,
    )

    out_json_path = Path(args.output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    json_payload = {
        "seed": args.seed,
        "samples_per_category": args.samples_per_category,
        "total_selected": len(selected_cases),
        "cases": selected_cases,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)
    print(f"Saved review JSON ({len(selected_cases)} cases) to {out_json_path}")

    out_md_path = Path(args.output_md)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)

    markdown_content = generate_markdown_review(selected_cases, seed=args.seed)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
    print(f"Saved review Markdown to {out_md_path}")


if __name__ == "__main__":
    main()
