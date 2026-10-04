"""Unit tests for review_locomo_evidence_samples diagnostic and review generation logic."""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
eval_path = str(_repo_root / "eval")
if eval_path not in sys.path:
    sys.path.insert(0, eval_path)

if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

import pytest
from review_locomo_evidence_samples import (
    extract_audit_entries,
    format_case_for_output,
    generate_markdown_review,
    load_audit_report,
    select_stratified_samples,
)


def _make_dummy_audit_entry(
    q_id: str,
    category: int,
    is_zero: bool = True,
    has_stronger: bool = False,
    mismatch_score: float = 1.0,
) -> dict:
    """Helper to generate mock audit entry dict for tests."""
    return {
        "question_id": q_id,
        "sample_id": "conv-1",
        "category": category,
        "category_label": f"Cat_{category}",
        "question": f"Question {q_id}?",
        "reference_answer": "sunset",
        "gold_evidence_ids": ["D1:1"],
        "gold_evidence_text": "Text for gold evidence",
        "answer_token_count": 1,
        "gold_overlap_tokens": [],
        "gold_overlap_count": 0,
        "gold_containment": 0.0 if is_zero else 0.5,
        "best_other_dia_id": "D2:1" if has_stronger else None,
        "best_other_speaker": "Alice" if has_stronger else None,
        "best_other_text": "Text for best other turn" if has_stronger else "",
        "best_other_containment": 1.0 if has_stronger else 0.0,
        "best_other_overlap_tokens": ["sunset"] if has_stronger else [],
        "is_zero_gold_overlap": is_zero,
        "is_weak_gold_overlap": is_zero,
        "has_stronger_other_turn": has_stronger,
        "mismatch_score": mismatch_score if has_stronger else 0.0,
    }


def test_extract_audit_entries():
    raw_list = [_make_dummy_audit_entry("q1", 1)]
    assert extract_audit_entries(raw_list) == raw_list

    raw_dict = {"audit_results": raw_list}
    assert extract_audit_entries(raw_dict) == raw_list

    raw_top20 = {"top_20_mismatches": raw_list}
    assert extract_audit_entries(raw_top20) == raw_list


def test_select_stratified_samples_count_and_deduplication():
    entries = []
    # Category 1: 30 items
    for i in range(30):
        entries.append(_make_dummy_audit_entry(f"c1_q{i}", 1, is_zero=True))
    # Category 2: 30 items
    for i in range(30):
        entries.append(_make_dummy_audit_entry(f"c2_q{i}", 2, is_zero=True))
    # Category 3: 10 items (fewer than 25)
    for i in range(10):
        entries.append(_make_dummy_audit_entry(f"c3_q{i}", 3, is_zero=True))
    # Category 4: 30 items
    for i in range(30):
        entries.append(_make_dummy_audit_entry(f"c4_q{i}", 4, is_zero=True))

    selected = select_stratified_samples(entries, samples_per_category=25, seed=42)

    cat_counts = {}
    q_ids = set()
    for item in selected:
        c = item["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
        q_ids.add(item["question_id"])

    assert cat_counts[1] == 25
    assert cat_counts[2] == 25
    assert cat_counts[3] == 10  # Only 10 available, so takes all 10
    assert cat_counts[4] == 25
    assert len(selected) == 85
    assert len(q_ids) == 85  # No duplicates


def test_deterministic_selection():
    entries = []
    for c in [1, 2, 3, 4]:
        for i in range(40):
            entries.append(_make_dummy_audit_entry(f"c{c}_q{i}", c, is_zero=(i % 2 == 0)))

    run1 = select_stratified_samples(entries, samples_per_category=25, seed=42)
    run2 = select_stratified_samples(entries, samples_per_category=25, seed=42)

    assert run1 == run2

    run_diff_seed = select_stratified_samples(entries, samples_per_category=25, seed=999)
    # Selected question IDs should differ with a different seed
    run1_ids = [x["question_id"] for x in run1]
    run_diff_ids = [x["question_id"] for x in run_diff_seed]
    assert run1_ids != run_diff_ids


def test_required_fields_present():
    entries = [_make_dummy_audit_entry("q1", 1, is_zero=True, has_stronger=True)]
    selected = select_stratified_samples(entries, samples_per_category=25, seed=42)

    assert len(selected) == 1
    case = selected[0]

    required_top_keys = {
        "question_id",
        "category",
        "category_label",
        "question",
        "reference_answer",
        "gold_evidence_ids",
        "gold_evidence_text",
        "best_non_gold_evidence_id",
        "best_non_gold_evidence_text",
        "lexical_overlap_scores",
    }
    for k in required_top_keys:
        assert k in case, f"Missing key '{k}' in selected case"

    scores = case["lexical_overlap_scores"]
    required_score_keys = {
        "gold_containment",
        "gold_overlap_tokens",
        "gold_overlap_count",
        "best_other_containment",
        "best_other_overlap_tokens",
        "mismatch_score",
        "is_zero_gold_overlap",
        "is_weak_gold_overlap",
        "has_stronger_other_turn",
    }
    for k in required_score_keys:
        assert k in scores, f"Missing score key '{k}' in lexical_overlap_scores"


def test_markdown_generation_checkboxes():
    entries = [_make_dummy_audit_entry("q1", 1)]
    cases = [format_case_for_output(e) for e in entries]

    md = generate_markdown_review(cases, seed=42)

    assert "- [ ] Correct gold evidence" in md
    assert "- [ ] Wrong gold evidence" in md
    assert "- [ ] Ambiguous" in md
    assert "- [ ] Multi-hop / reasoning" in md
    # Ensure no pre-checked boxes exist
    assert "- [x]" not in md.lower()


def test_end_to_end_with_report_file():
    report_file = Path(_repo_root / "eval" / "results" / "evidence_audit_report.json")
    if not report_file.exists():
        pytest.skip("evidence_audit_report.json not found")

    report_data = load_audit_report(report_file)
    selected = select_stratified_samples(report_data, samples_per_category=25, seed=42)

    assert len(selected) == 100
    cat_counts = {}
    q_ids = set()

    for case in selected:
        c = case["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
        q_ids.add(case["question_id"])

    assert cat_counts[1] == 25
    assert cat_counts[2] == 25
    assert cat_counts[3] == 25
    assert cat_counts[4] == 25
    assert len(q_ids) == 100  # No duplicate question IDs
