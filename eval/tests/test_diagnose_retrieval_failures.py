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
from storage.models import MemoryFact
from diagnose_retrieval_failures import (
    check_gold_hits,
    find_gold_evidence_rank,
    format_diagnostic_report,
    get_fact_dia_id,
    get_fact_speaker,
)


def test_get_fact_dia_id_from_metadata():
    fact = MemoryFact(
        user_id="user1",
        content="Test content",
        metadata={"dia_id": "D1:12", "speaker": "Melanie"},
    )
    assert get_fact_dia_id(fact) == "D1:12"


def test_get_fact_dia_id_from_source_message_ids():
    fact = MemoryFact(
        user_id="user1",
        content="Test content",
        source_message_ids=["D2:8"],
        metadata={},
    )
    assert get_fact_dia_id(fact) == "D2:8"


def test_get_fact_speaker():
    fact = MemoryFact(
        user_id="user1",
        content="Test content",
        metadata={"speaker": "Caroline"},
    )
    assert get_fact_speaker(fact) == "Caroline"


def test_find_gold_evidence_rank():
    facts = [
        MemoryFact(user_id="u", content="c1", metadata={"dia_id": "D1:1"}),
        MemoryFact(user_id="u", content="c2", metadata={"dia_id": "D1:12"}),
        MemoryFact(user_id="u", content="c3", metadata={"dia_id": "D1:15"}),
    ]

    assert find_gold_evidence_rank(facts, "D1:12") == 2
    assert find_gold_evidence_rank(facts, "D2:8") is None


def test_check_gold_hits():
    hits_top_5 = check_gold_hits(5)
    assert hits_top_5 == {10: True, 20: True, 50: True, 100: True}

    hits_top_38 = check_gold_hits(38)
    assert hits_top_38 == {10: False, 20: False, 50: True, 100: True}

    hits_not_found = check_gold_hits(None)
    assert hits_not_found == {10: False, 20: False, 50: False, 100: False}


def test_format_diagnostic_report():
    diag_data = {
        "question_id": "conv-26_q2",
        "question": "When did Melanie paint a sunrise?",
        "gold_evidence_dia_id": "D1:12",
        "target_speaker": "Melanie",
        "config_name": "1. semantic-only",
        "candidate_count": 150,
        "gold_rank": 5,
        "hits": {10: True, 20: True, 50: True, 100: True},
        "top_10_results": [
            {
                "rank": 1,
                "dia_id": "D1:14",
                "speaker": "Melanie",
                "content": "Sample content text",
                "score": 0.95,
                "semantic_score": 0.8,
                "bm25_score": 1.0,
            }
        ],
    }

    report = format_diagnostic_report(diag_data)

    assert "Question ID: conv-26_q2" in report
    assert "Gold Evidence dia_id: D1:12" in report
    assert "Target Speaker: Melanie" in report
    assert "Candidate Count: 150" in report
    assert "Gold Exact Rank: 5" in report
    assert "Gold in Top 10: True" in report
    assert "dia_id: D1:14" in report
    assert "fused_score: 0.9500" in report
