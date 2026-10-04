#!/usr/bin/env python3
"""Analyze manually classified 100-case evidence review set and connect to retrieval results.

Outputs:
- eval/results/manual_evidence_review_analysis.json
- eval/results/manual_evidence_review_analysis.md

Usage:
    python eval/analyze_manual_evidence_review.py
    python eval/analyze_manual_evidence_review.py --retrieval-results eval/results/flat_baseline_v2.jsonl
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

CATEGORIES_MAP = {
    1: "Single-hop",
    2: "Temporal",
    3: "Multi-hop",
    4: "Open-domain",
}

VALID_MANUAL_LABELS = {
    "Correct gold evidence",
    "Wrong gold evidence",
    "Ambiguous",
    "Multi-hop / reasoning",
}

K_VALUES = [5, 10, 20, 50, 100]


def parse_markdown_classifications(md_path: str | Path) -> list[dict[str, Any]]:
    """Parse manual classifications from review Markdown file.

    Args:
        md_path: Path to locomo_evidence_manual_review.md file.

    Returns:
        List of dicts containing question_id, category, category_label, and manual_label.

    Raises:
        FileNotFoundError: If md_path does not exist.
        ValueError: If a case cannot be parsed or has multiple/missing checked labels.
    """
    p = Path(md_path)
    if not p.exists():
        raise FileNotFoundError(f"Review Markdown file not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        content = f.read()

    case_blocks = content.split("### Case ")
    parsed_cases: list[dict[str, Any]] = []

    for idx, block in enumerate(case_blocks[1:], start=1):
        lines = block.splitlines()

        m_qid = re.search(r"-\s*\*\*Question ID\*\*:\s*`([^`]+)`", block)
        if not m_qid:
            m_qid_header = re.search(r"^`([^`]+)`", lines[0].strip()) if lines else None
            qid = m_qid_header.group(1) if m_qid_header else ""
        else:
            qid = m_qid.group(1)

        m_cat = re.search(r"-\s*\*\*Category\*\*:\s*Category\s*(\d+)", block)
        cat_id = int(m_cat.group(1)) if m_cat else 1

        checked_matches = re.findall(r"-\s*\[[xX]\]\s*(.*)", block)
        if not checked_matches:
            raise ValueError(f"No checked label found for case {idx} (question_id: {qid}) in {p}")
        if len(checked_matches) > 1:
            raise ValueError(
                f"Multiple checked labels found for case {idx} (question_id: {qid}): {checked_matches}"
            )

        raw_label = checked_matches[0].strip()
        matched_label = None
        for valid in VALID_MANUAL_LABELS:
            if raw_label.lower() == valid.lower():
                matched_label = valid
                break

        if not matched_label:
            raise ValueError(
                f"Invalid manual label '{raw_label}' for case {idx} (question_id: {qid})"
            )

        cat_label = CATEGORIES_MAP.get(cat_id, f"Category_{cat_id}")

        parsed_cases.append(
            {
                "case_index": idx,
                "question_id": qid,
                "category": cat_id,
                "category_label": cat_label,
                "manual_label": matched_label,
            }
        )

    return parsed_cases


def load_review_json_metadata(json_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load metadata mapping question_id to non-gold evidence details from review JSON file.

    Args:
        json_path: Path to locomo_evidence_manual_review.json or audit report.

    Returns:
        Dict mapping question_id to case details.
    """
    p = Path(json_path)
    if not p.exists():
        return {}

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("cases", []) if isinstance(data, dict) else data
    if not isinstance(cases, list):
        return {}

    meta_map: dict[str, dict[str, Any]] = {}
    for c in cases:
        qid = str(c.get("question_id", ""))
        if qid:
            meta_map[qid] = c

    return meta_map


def load_retrieval_results(jsonl_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load retrieval results mapping question_id to evaluation result dict.

    Args:
        jsonl_path: Path to per-query retrieval evaluation JSONL file.

    Returns:
        Dict mapping question_id to retrieval result dictionary.
    """
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"Retrieval results JSONL file not found: {p}")

    retrieval_map: dict[str, dict[str, Any]] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            row = json.loads(line_str)
            qid = str(row.get("question_id", ""))
            if qid:
                retrieval_map[qid] = row

    return retrieval_map


def compute_metrics_by_manual_label(
    cases: list[dict[str, Any]],
    retrieval_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute Recall@K metrics for each manual label.

    Args:
        cases: List of parsed review case dictionaries.
        retrieval_map: Dict mapping question_id to retrieval result dict.

    Returns:
        Dict mapping manual label to computed metrics and case count.
    """
    results: dict[str, dict[str, Any]] = {}

    for label in sorted(VALID_MANUAL_LABELS):
        label_cases = [c for c in cases if c["manual_label"] == label]
        n_cases = len(label_cases)

        recalls_by_k: dict[int, float] = {}
        for k in K_VALUES:
            metric_key = f"recall_at_{k}"
            vals: list[float] = []
            for c in label_cases:
                qid = c["question_id"]
                r_info = retrieval_map.get(qid, {})
                v = r_info.get(metric_key)
                vals.append(float(v) if v is not None else 0.0)

            mean_val = sum(vals) / float(len(vals)) if vals else 0.0
            recalls_by_k[k] = mean_val

        results[label] = {
            "count": n_cases,
            "diagnostic_only": bool(label == "Wrong gold evidence"),
            "recall_at_5": recalls_by_k[5],
            "recall_at_10": recalls_by_k[10],
            "recall_at_20": recalls_by_k[20],
            "recall_at_50": recalls_by_k[50],
            "recall_at_100": recalls_by_k[100],
        }

    return results


def compute_non_gold_retrieval_comparison(
    cases: list[dict[str, Any]],
    meta_map: dict[str, dict[str, Any]],
    retrieval_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute separate retrieval success metrics for cases with manually identified better non-gold evidence.

    Args:
        cases: List of parsed review case dicts.
        meta_map: Metadata mapping question_id to case details (containing best_non_gold_evidence_id).
        retrieval_map: Dict mapping question_id to retrieval result dict.

    Returns:
        Dict containing gold and non-gold retrieval success rates across depths K.
    """
    has_non_gold = [
        c
        for c in cases
        if meta_map.get(c["question_id"], {}).get("best_non_gold_evidence_id")
    ]
    n_cases = len(has_non_gold)

    gold_success: dict[int, float] = {}
    non_gold_success: dict[int, float] = {}

    for k in K_VALUES:
        gold_hits = 0
        non_gold_hits = 0

        for c in has_non_gold:
            qid = c["question_id"]
            r_info = retrieval_map.get(qid, {})
            g_rec = r_info.get(f"recall_at_{k}")
            if g_rec is not None and float(g_rec) > 0.0:
                gold_hits += 1

            non_gold_id = meta_map[qid].get("best_non_gold_evidence_id")
            retrieved_ids = r_info.get("retrieved_source_message_ids", [])[:k]
            if non_gold_id and non_gold_id in retrieved_ids:
                non_gold_hits += 1

        gold_success[k] = gold_hits / float(n_cases) if n_cases > 0 else 0.0
        non_gold_success[k] = non_gold_hits / float(n_cases) if n_cases > 0 else 0.0

    return {
        "cases_with_better_non_gold_count": n_cases,
        "gold_evidence_retrieved_at_k": {
            f"R@{k}": gold_success[k] for k in K_VALUES
        },
        "better_non_gold_evidence_retrieved_at_k": {
            f"R@{k}": non_gold_success[k] for k in K_VALUES
        },
    }


def compute_category_label_breakdown(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compute count breakdown by category and manual label.

    Args:
        cases: List of parsed review case dicts.

    Returns:
        Dict mapping Category label (e.g. 'Category 1 (Single-hop)') to dict of manual label counts.
    """
    breakdown: dict[str, dict[str, int]] = {}

    for cat_id in sorted(CATEGORIES_MAP.keys()):
        cat_name = CATEGORIES_MAP[cat_id]
        cat_key = f"Category {cat_id} ({cat_name})"
        cat_cases = [c for c in cases if c["category"] == cat_id]

        label_counts: dict[str, int] = {lbl: 0 for lbl in sorted(VALID_MANUAL_LABELS)}
        for c in cat_cases:
            lbl = c["manual_label"]
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        breakdown[cat_key] = label_counts

    return breakdown


def generate_markdown_report(analysis_data: dict[str, Any]) -> str:
    """Format analysis dictionary into structured Markdown report.

    Args:
        analysis_data: Analysis dictionary containing counts, breakdowns, and metrics.

    Returns:
        Formatted Markdown report string.
    """
    lines: list[str] = []
    lines.append("# Manual Evidence Review Analysis")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(f"- **Total Reviewed Cases**: {analysis_data['total_cases']}")
    lines.append(
        f"- **Retrieval Source File**: `{analysis_data['retrieval_results_source']}`"
    )
    lines.append("")

    lines.append("## 1. Overall Counts by Manual Label")
    lines.append("")
    lines.append("| Manual Label | Case Count | Percentage | Note |")
    lines.append("|---|---|---|---|")
    total = analysis_data["total_cases"]
    for lbl, cnt in analysis_data["overall_counts"].items():
        pct = (cnt / total * 100) if total > 0 else 0.0
        note = "Diagnostic only" if lbl == "Wrong gold evidence" else "Standard"
        lines.append(f"| {lbl} | {cnt} | {pct:.1f}% | {note} |")

    lines.append("")
    lines.append("## 2. Counts by Category and Manual Label")
    lines.append("")

    labels_list = sorted(VALID_MANUAL_LABELS)
    header = "| Category | " + " | ".join(labels_list) + " | Total |"
    sep = "|---| " + " | ".join("---" for _ in labels_list) + " | --- |"
    lines.append(header)
    lines.append(sep)

    for cat_name, counts in analysis_data["counts_by_category"].items():
        row_total = sum(counts.values())
        vals_str = " | ".join(str(counts[lbl]) for lbl in labels_list)
        lines.append(f"| {cat_name} | {vals_str} | {row_total} |")

    lines.append("")
    lines.append("## 3. Retrieval Recall@K Metrics by Manual Label")
    lines.append("")
    lines.append(
        "| Manual Label | Count | R@5 | R@10 | R@20 | R@50 | R@100 | Status |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")

    for lbl, metrics in analysis_data["metrics_by_manual_label"].items():
        cnt = metrics["count"]
        r5 = metrics["recall_at_5"] * 100
        r10 = metrics["recall_at_10"] * 100
        r20 = metrics["recall_at_20"] * 100
        r50 = metrics["recall_at_50"] * 100
        r100 = metrics["recall_at_100"] * 100
        status = "**DIAGNOSTIC ONLY**" if metrics.get("diagnostic_only") else "Valid"
        lines.append(
            f"| {lbl} | {cnt} | {r5:.1f}% | {r10:.1f}% | {r20:.1f}% | {r50:.1f}% | {r100:.1f}% | {status} |"
        )

    lines.append("")
    lines.append("## 4. Better Non-Gold Evidence Retrieval Comparison")
    non_gold = analysis_data["better_non_gold_comparison"]
    lines.append(
        f"- **Cases with Manually Identified Better Non-Gold Evidence**: {non_gold['cases_with_better_non_gold_count']}"
    )
    lines.append("")
    lines.append("| Evidence Type | R@5 | R@10 | R@20 | R@50 | R@100 |")
    lines.append("|---|---|---|---|---|---|")

    g_succ = non_gold["gold_evidence_retrieved_at_k"]
    ng_succ = non_gold["better_non_gold_evidence_retrieved_at_k"]

    g_row = " | ".join(f"{g_succ[f'R@{k}']*100:.1f}%" for k in K_VALUES)
    ng_row = " | ".join(f"{ng_succ[f'R@{k}']*100:.1f}%" for k in K_VALUES)

    lines.append(f"| Gold Evidence | {g_row} |")
    lines.append(f"| Better Non-Gold Evidence | {ng_row} |")

    lines.append("")
    lines.append("## 5. Correct Gold Evidence Performance (40 Cases)")
    correct_m = analysis_data["metrics_by_manual_label"].get("Correct gold evidence", {})
    lines.append(
        f"- **Recall@5**: {correct_m.get('recall_at_5', 0)*100:.1f}%\n"
        f"- **Recall@10**: {correct_m.get('recall_at_10', 0)*100:.1f}%\n"
        f"- **Recall@20**: {correct_m.get('recall_at_20', 0)*100:.1f}%\n"
        f"- **Recall@50**: {correct_m.get('recall_at_50', 0)*100:.1f}%\n"
        f"- **Recall@100**: {correct_m.get('recall_at_100', 0)*100:.1f}%"
    )

    lines.append("")
    lines.append("## 6. Wrong Gold Evidence Performance (8 Cases - DIAGNOSTIC ONLY)")
    wrong_m = analysis_data["metrics_by_manual_label"].get("Wrong gold evidence", {})
    lines.append("> [!IMPORTANT] The metrics below are for diagnostic failure analysis only and MUST NOT be treated as benchmark metrics.")
    lines.append(
        f"- **Recall@5**: {wrong_m.get('recall_at_5', 0)*100:.1f}%\n"
        f"- **Recall@10**: {wrong_m.get('recall_at_10', 0)*100:.1f}%\n"
        f"- **Recall@20**: {wrong_m.get('recall_at_20', 0)*100:.1f}%\n"
        f"- **Recall@50**: {wrong_m.get('recall_at_50', 0)*100:.1f}%\n"
        f"- **Recall@100**: {wrong_m.get('recall_at_100', 0)*100:.1f}%"
    )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for manual review analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze manually classified 100-case review set against retrieval results."
    )
    parser.add_argument(
        "--review-md",
        type=str,
        default="eval/results/locomo_evidence_manual_review.md",
        help="Path to locomo_evidence_manual_review.md file.",
    )
    parser.add_argument(
        "--review-json",
        type=str,
        default="eval/results/locomo_evidence_manual_review.json",
        help="Path to locomo_evidence_manual_review.json file.",
    )
    parser.add_argument(
        "--retrieval-results",
        type=str,
        default="eval/results/flat_baseline_v2.jsonl",
        help="Path to per-query retrieval evaluation JSONL file.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="eval/results/manual_evidence_review_analysis.json",
        help="Path for output analysis JSON file.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="eval/results/manual_evidence_review_analysis.md",
        help="Path for output analysis Markdown file.",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    md_path = Path(args.review_md)
    json_path = Path(args.review_json)
    retrieval_path = Path(args.retrieval_results)

    print(f"Parsing manual classifications from {md_path}...")
    parsed_cases = parse_markdown_classifications(md_path)
    print(f"Successfully parsed {len(parsed_cases)} review cases.")

    print(f"Loading metadata from {json_path}...")
    meta_map = load_review_json_metadata(json_path)

    print(f"Loading retrieval results from {retrieval_path}...")
    retrieval_map = load_retrieval_results(retrieval_path)

    missing_qids = [c["question_id"] for c in parsed_cases if c["question_id"] not in retrieval_map]
    if missing_qids:
        raise ValueError(
            f"Found {len(missing_qids)} review question_ids missing from retrieval results: {missing_qids[:5]}"
        )

    overall_counts: dict[str, int] = {lbl: 0 for lbl in sorted(VALID_MANUAL_LABELS)}
    for c in parsed_cases:
        lbl = c["manual_label"]
        overall_counts[lbl] = overall_counts.get(lbl, 0) + 1

    counts_by_category = compute_category_label_breakdown(parsed_cases)
    metrics_by_manual_label = compute_metrics_by_manual_label(parsed_cases, retrieval_map)
    better_non_gold_comparison = compute_non_gold_retrieval_comparison(
        parsed_cases, meta_map, retrieval_map
    )

    analysis_payload: dict[str, Any] = {
        "total_cases": len(parsed_cases),
        "review_md_source": str(md_path),
        "retrieval_results_source": str(retrieval_path),
        "overall_counts": overall_counts,
        "counts_by_category": counts_by_category,
        "metrics_by_manual_label": metrics_by_manual_label,
        "better_non_gold_comparison": better_non_gold_comparison,
    }

    out_json_path = Path(args.output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(analysis_payload, f, indent=2)
    print(f"Saved JSON analysis report to {out_json_path}")

    out_md_path = Path(args.output_md)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    md_report_content = generate_markdown_report(analysis_payload)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(md_report_content)
    print(f"Saved Markdown analysis report to {out_md_path}")


if __name__ == "__main__":
    main()
