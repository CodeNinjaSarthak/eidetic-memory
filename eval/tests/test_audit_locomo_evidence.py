"""Unit tests for LoCoMo evidence audit diagnostic logic."""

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
from audit_locomo_evidence import (
    audit_single_qa_entry,
    calculate_lexical_overlap,
    compute_aggregate_statistics,
    extract_turns_map,
    normalize_and_tokenize,
)


def test_normalize_and_tokenize():
    text = "The quick brown fox jumps over the lazy dog! Year 2023."
    tokens = normalize_and_tokenize(text)
    assert "quick" in tokens
    assert "brown" in tokens
    assert "fox" in tokens
    assert "jumps" in tokens
    assert "lazy" in tokens
    assert "dog" in tokens
    assert "2023" in tokens
    assert "the" not in tokens  # Stop word
    assert "over" not in tokens  # Stop word


def test_extract_turns_map():
    conversation = {
        "speaker_a": "Alice",
        "speaker_b": "Bob",
        "session_1": [
            {"dia_id": "D1:1", "speaker": "Alice", "text": "Hello Bob!"},
            {"dia_id": "D1:2", "speaker": "Bob", "text": "Hi Alice, nice day."},
        ],
    }
    turns_map = extract_turns_map(conversation)
    assert "D1:1" in turns_map
    assert turns_map["D1:1"]["speaker"] == "Alice"
    assert turns_map["D1:1"]["text"] == "Hello Bob!"
    assert "D1:2" in turns_map


def test_calculate_lexical_overlap():
    ans_tokens = {"sunset", "lake"}
    target_tokens = {"lake", "sunset", "painting", "2023"}

    res = calculate_lexical_overlap(ans_tokens, target_tokens)
    assert res["overlap_count"] == 2
    assert res["containment"] == 1.0
    assert res["overlap_tokens"] == ["lake", "sunset"]

    # Empty answer tokens case
    empty_res = calculate_lexical_overlap(set(), target_tokens)
    assert empty_res["containment"] == 0.0
    assert empty_res["overlap_count"] == 0


def test_audit_single_qa_entry():
    turns_map = {
        "D1:1": {"dia_id": "D1:1", "speaker": "Alice", "text": "I like painting landscapes."},
        "D1:2": {"dia_id": "D1:2", "speaker": "Bob", "text": "You should check out my art."},
        "D1:3": {"dia_id": "D1:3", "speaker": "Alice", "text": "I painted a lake sunset last year."},
    }

    qa_entry = {
        "id": "conv-1_q1",
        "category": 1,
        "question": "What did Alice paint?",
        "answer": "lake sunset",
        "evidence": ["D1:1"],  # Intentionally mismatching gold evidence
    }

    audit = audit_single_qa_entry(qa_entry, turns_map, sample_id="conv-1", q_index=1)

    assert audit["question_id"] == "conv-1_q1"
    assert audit["gold_containment"] == 0.0  # D1:1 does not mention lake/sunset
    assert audit["best_other_dia_id"] == "D1:3"
    assert audit["best_other_containment"] == 1.0  # D1:3 has lake & sunset
    assert audit["has_stronger_other_turn"] is True
    assert audit["is_zero_gold_overlap"] is True


def test_compute_aggregate_statistics():
    audit_results = [
        {
            "question_id": "q1",
            "category": 1,
            "answer_token_count": 2,
            "is_zero_gold_overlap": True,
            "is_weak_gold_overlap": True,
            "has_stronger_other_turn": True,
            "mismatch_score": 1.0,
            "best_other_containment": 1.0,
        },
        {
            "question_id": "q2",
            "category": 1,
            "answer_token_count": 2,
            "is_zero_gold_overlap": False,
            "is_weak_gold_overlap": False,
            "has_stronger_other_turn": False,
            "mismatch_score": 0.0,
            "best_other_containment": 0.0,
        },
    ]

    stats = compute_aggregate_statistics(audit_results)
    assert stats["total_questions"] == 2
    assert stats["evaluated_questions_with_answers"] == 2
    assert stats["zero_gold_overlap_count"] == 1
    assert stats["weak_gold_overlap_count"] == 1
    assert stats["stronger_other_turn_count"] == 1
    assert "1" in stats["category_breakdown"]
    assert len(stats["top_20_mismatches"]) == 2
