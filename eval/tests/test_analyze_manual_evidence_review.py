"""Unit tests for analyze_manual_evidence_review script."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
eval_path = str(_repo_root / "eval")
if eval_path not in sys.path:
    sys.path.insert(0, eval_path)

if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

from analyze_manual_evidence_review import (
    compute_category_label_breakdown,
    compute_metrics_by_manual_label,
    compute_non_gold_retrieval_comparison,
    generate_markdown_report,
    load_retrieval_results,
    load_review_json_metadata,
    parse_markdown_classifications,
)


def test_parse_markdown_classifications_valid(tmp_path: Path) -> None:
    md_content = """# LoCoMo Evidence Audit Manual Review Set

### Case 1: `conv-1_q1`
- **Question ID**: `conv-1_q1`
- **Category**: Category 1 (Single-hop)
- **Manual Classification**:
  - [x] Correct gold evidence
  - [ ] Wrong gold evidence
  - [ ] Ambiguous
  - [ ] Multi-hop / reasoning

---

### Case 2: `conv-1_q2`
- **Question ID**: `conv-1_q2`
- **Category**: Category 2 (Temporal)
- **Manual Classification**:
  - [ ] Correct gold evidence
  - [X] Wrong gold evidence
  - [ ] Ambiguous
  - [ ] Multi-hop / reasoning
"""
    md_file = tmp_path / "review.md"
    md_file.write_text(md_content, encoding="utf-8")

    parsed = parse_markdown_classifications(md_file)
    assert len(parsed) == 2

    assert parsed[0]["question_id"] == "conv-1_q1"
    assert parsed[0]["category"] == 1
    assert parsed[0]["manual_label"] == "Correct gold evidence"

    assert parsed[1]["question_id"] == "conv-1_q2"
    assert parsed[1]["category"] == 2
    assert parsed[1]["manual_label"] == "Wrong gold evidence"


def test_parse_markdown_classifications_missing_checkbox(tmp_path: Path) -> None:
    md_content = """### Case 1: `conv-1_q1`
- **Question ID**: `conv-1_q1`
- **Category**: Category 1 (Single-hop)
- **Manual Classification**:
  - [ ] Correct gold evidence
  - [ ] Wrong gold evidence
  - [ ] Ambiguous
  - [ ] Multi-hop / reasoning
"""
    md_file = tmp_path / "invalid_review.md"
    md_file.write_text(md_content, encoding="utf-8")

    with pytest.raises(ValueError, match="No checked label found"):
        parse_markdown_classifications(md_file)


def test_parse_markdown_classifications_multiple_checked(tmp_path: Path) -> None:
    md_content = """### Case 1: `conv-1_q1`
- **Question ID**: `conv-1_q1`
- **Category**: Category 1 (Single-hop)
- **Manual Classification**:
  - [x] Correct gold evidence
  - [x] Wrong gold evidence
  - [ ] Ambiguous
  - [ ] Multi-hop / reasoning
"""
    md_file = tmp_path / "multi_checked.md"
    md_file.write_text(md_content, encoding="utf-8")

    with pytest.raises(ValueError, match="Multiple checked labels found"):
        parse_markdown_classifications(md_file)


def test_compute_metrics_by_manual_label() -> None:
    cases = [
        {"question_id": "q1", "category": 1, "manual_label": "Correct gold evidence"},
        {"question_id": "q2", "category": 1, "manual_label": "Correct gold evidence"},
        {"question_id": "q3", "category": 2, "manual_label": "Wrong gold evidence"},
    ]

    retrieval_map = {
        "q1": {"recall_at_5": 1.0, "recall_at_10": 1.0, "recall_at_20": 1.0, "recall_at_50": 1.0, "recall_at_100": 1.0},
        "q2": {"recall_at_5": 0.0, "recall_at_10": 1.0, "recall_at_20": 1.0, "recall_at_50": 1.0, "recall_at_100": 1.0},
        "q3": {"recall_at_5": 0.0, "recall_at_10": 0.0, "recall_at_20": 1.0, "recall_at_50": 1.0, "recall_at_100": 1.0},
    }

    res = compute_metrics_by_manual_label(cases, retrieval_map)

    correct_m = res["Correct gold evidence"]
    assert correct_m["count"] == 2
    assert correct_m["recall_at_5"] == 0.5
    assert correct_m["recall_at_10"] == 1.0
    assert correct_m["diagnostic_only"] is False

    wrong_m = res["Wrong gold evidence"]
    assert wrong_m["count"] == 1
    assert wrong_m["recall_at_5"] == 0.0
    assert wrong_m["recall_at_20"] == 1.0
    assert wrong_m["diagnostic_only"] is True


def test_compute_non_gold_retrieval_comparison() -> None:
    cases = [
        {"question_id": "q1", "manual_label": "Wrong gold evidence"},
        {"question_id": "q2", "manual_label": "Ambiguous"},
    ]

    meta_map = {
        "q1": {"best_non_gold_evidence_id": "D2:1"},
        "q2": {"best_non_gold_evidence_id": "D3:5"},
    }

    retrieval_map = {
        "q1": {
            "recall_at_5": 0.0,
            "recall_at_10": 1.0,
            "retrieved_source_message_ids": ["D2:1", "D10:1"],
        },
        "q2": {
            "recall_at_5": 1.0,
            "recall_at_10": 1.0,
            "retrieved_source_message_ids": ["D1:1", "D1:2"],
        },
    }

    comparison = compute_non_gold_retrieval_comparison(cases, meta_map, retrieval_map)

    assert comparison["cases_with_better_non_gold_count"] == 2
    # Gold recall at 5: q1=0, q2=1 -> mean 0.5
    assert comparison["gold_evidence_retrieved_at_k"]["R@5"] == 0.5
    # Better non-gold recall at 5: q1 has D2:1 in top 5 -> hit; q2 does not have D3:5 -> miss -> mean 0.5
    assert comparison["better_non_gold_evidence_retrieved_at_k"]["R@5"] == 0.5


def test_compute_category_label_breakdown() -> None:
    cases = [
        {"category": 1, "manual_label": "Correct gold evidence"},
        {"category": 1, "manual_label": "Ambiguous"},
        {"category": 2, "manual_label": "Wrong gold evidence"},
        {"category": 3, "manual_label": "Multi-hop / reasoning"},
    ]

    breakdown = compute_category_label_breakdown(cases)
    assert breakdown["Category 1 (Single-hop)"]["Correct gold evidence"] == 1
    assert breakdown["Category 1 (Single-hop)"]["Ambiguous"] == 1
    assert breakdown["Category 2 (Temporal)"]["Wrong gold evidence"] == 1
    assert breakdown["Category 3 (Multi-hop)"]["Multi-hop / reasoning"] == 1
