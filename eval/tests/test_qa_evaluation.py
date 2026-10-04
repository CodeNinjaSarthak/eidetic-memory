"""Unit tests for the QA evaluation layer."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import AsyncMock, MagicMock

_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)

if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

import pytest

from eval.locomo_loader import extract_qa_entries
from eval.models import QAEvaluationResult
from eval.qa_aggregation import aggregate_qa_results
from eval.qa_generator import (
    QA_SYSTEM_PROMPT,
    format_qa_context,
    generate_qa_answer,
)
from eval.qa_metrics import (
    calculate_adversarial_metrics,
    exact_match_score,
    normalize_answer,
    token_f1_score,
)
from storage.models import MemoryFact


def test_loader_preserves_adversarial_and_reference_answers():
    sample_dataset = [
        {
            "sample_id": "conv1",
            "conversation": {
                "session_1": [
                    {"dia_id": "D1:1", "speaker": "Alice", "text": "I went to Paris."}
                ]
            },
            "qa": [
                {
                    "id": "q1",
                    "category": 1,
                    "question": "Where did Alice go?",
                    "answer": "Paris",
                    "evidence": ["D1:1"],
                },
                {
                    "id": "q2",
                    "category": 5,
                    "question": "Where did Alice go in winter?",
                    "adversarial_answer": "London",
                    "evidence": ["D1:1"],
                },
            ],
        }
    ]

    qa_entries = extract_qa_entries(sample_dataset, include_adversarial=True)
    assert len(qa_entries) == 2

    # Category 1 check
    q1 = qa_entries[0]
    assert q1["category"] == 1
    assert q1["answer"] == "Paris"
    assert q1.get("adversarial_answer") is None

    # Category 5 check
    q2 = qa_entries[1]
    assert q2["category"] == 5
    assert q2["answer"] == ""
    assert q2["adversarial_answer"] == "London"


def test_normalization():
    assert normalize_answer("  The Quick, Brown Fox! ") == "quick brown fox"
    assert normalize_answer("An apple and a banana") == "apple and banana"
    assert normalize_answer("") == ""
    assert normalize_answer(None) == ""


def test_exact_match_score():
    assert exact_match_score("The Cat", "cat") == 1.0
    assert exact_match_score("Dog", "Cat") == 0.0
    assert exact_match_score("", "") == 1.0
    assert exact_match_score("cat", "") == 0.0


def test_token_f1_score():
    assert token_f1_score("The red cat", "red cat") == 1.0
    # "big red cat" vs "red cat" -> pred=["big","red","cat"], ref=["red","cat"]
    # common = 2, precision = 2/3, recall = 2/2 = 1.0, F1 = 2*(2/3)/(5/3) = 4/5 = 0.8
    assert pytest.approx(token_f1_score("The big red cat", "red cat"), 0.01) == 0.8
    assert token_f1_score("", "") == 1.0
    assert token_f1_score("cat", "") == 0.0
    assert token_f1_score("", "cat") == 0.0
    assert token_f1_score("dog", "cat") == 0.0


def test_category_5_adversarial_metrics():
    # Model reproduced adversarial answer (failure / match)
    match, resistance = calculate_adversarial_metrics("self-care is important", "Self-Care is Important")
    assert match == 1.0
    assert resistance == 0.0

    # Model resisted adversarial answer
    match, resistance = calculate_adversarial_metrics("I am not sure based on memories", "Self-Care is Important")
    assert match == 0.0
    assert resistance == 1.0

    # Missing adversarial answer fallback
    match, resistance = calculate_adversarial_metrics("anything", None)
    assert match == 0.0
    assert resistance == 1.0


def test_qa_result_schema_category_5_null_fields():
    res = QAEvaluationResult(
        question_id="q5",
        category=5,
        question="Adversarial question?",
        generated_answer="Some answer",
        reference_answer=None,
        adversarial_answer="Wrong answer",
        exact_match=None,
        token_f1=None,
        adversarial_answer_match=0.0,
        adversarial_resistance=1.0,
        retrieved_memory_ids=["m1"],
        final_retrieved_memory_ids=["m1"],
        gold_evidence_ids=["D1:1"],
        retrieval_mode="flat",
    )
    d = res.to_dict()

    assert d["reference_answer"] is None
    assert d["exact_match"] is None
    assert d["token_f1"] is None
    assert d["adversarial_answer"] == "Wrong answer"
    assert d["adversarial_answer_match"] == 0.0
    assert d["adversarial_resistance"] == 1.0


def test_qa_result_schema_category_1_null_fields():
    res = QAEvaluationResult(
        question_id="q1",
        category=1,
        question="Single-hop question?",
        generated_answer="Paris",
        reference_answer="Paris",
        adversarial_answer=None,
        exact_match=1.0,
        token_f1=1.0,
        adversarial_answer_match=None,
        adversarial_resistance=None,
        retrieved_memory_ids=["m1"],
        final_retrieved_memory_ids=["m1"],
        gold_evidence_ids=["D1:1"],
        retrieval_mode="flat",
    )
    d = res.to_dict()

    assert d["reference_answer"] == "Paris"
    assert d["exact_match"] == 1.0
    assert d["token_f1"] == 1.0
    assert d["adversarial_answer"] is None
    assert d["adversarial_answer_match"] is None
    assert d["adversarial_resistance"] is None


def test_format_qa_context_metadata():
    fact = MemoryFact(
        id="m1",
        user_id="user1",
        content="Caroline visited Japan in spring.",
        metadata={"speaker": "Caroline", "source_timestamp": "2023-04-10"},
    )
    context = format_qa_context([fact])
    assert "Memory 1 [Speaker: Caroline, Conversation date/time: 2023-04-10]:" in context
    assert "Caroline visited Japan in spring." in context


@pytest.mark.asyncio
async def test_generate_qa_answer_prompt_construction():
    mock_ollama = MagicMock()
    mock_ollama.complete_native = AsyncMock(return_value="Caroline visited Japan.")

    fact = MemoryFact(
        id="m1",
        user_id="user1",
        content="Caroline visited Japan in spring.",
        metadata={"speaker": "Caroline"},
    )

    ans, lat = await generate_qa_answer(
        question="Where did Caroline visit?",
        memories=[fact],
        ollama_service=mock_ollama,
    )

    assert ans == "Caroline visited Japan."
    assert lat >= 0.0

    mock_ollama.complete_native.assert_called_once()
    call_kwargs = mock_ollama.complete_native.call_args.kwargs
    messages = call_kwargs["messages"]
    user_content = messages[0]["content"]

    # Verify context and question are in prompt
    assert "Caroline visited Japan in spring." in user_content
    assert "Question: Where did Caroline visit?" in user_content

    # Ensure gold answer or gold evidence IDs are not present in prompt
    assert "D1:1" not in user_content
    assert "reference_answer" not in user_content
    assert call_kwargs["system"] == QA_SYSTEM_PROMPT


def test_qa_system_prompt_constraints():
    assert "ONLY the supplied memories" in QA_SYSTEM_PROMPT
    assert "Return ONLY the answer itself" in QA_SYSTEM_PROMPT
    assert "Be concise and match the granularity requested by the question" in QA_SYSTEM_PROMPT
    assert 'The provided "Conversation date/time" is the date/time of the conversation containing that memory' in QA_SYSTEM_PROMPT
    assert 'Relative expressions in the memory such as "yesterday", "last week", "last year", etc. must be interpreted relative to that conversation date/time' in QA_SYSTEM_PROMPT
    assert "Do not output the conversation timestamp itself unless it is actually the answer to the question" in QA_SYSTEM_PROMPT
    assert 'For questions asking "when"' in QA_SYSTEM_PROMPT
    assert "For questions asking for a fact/list" in QA_SYSTEM_PROMPT
    assert 'Do not mention "Memory 1", "Memory 2"' in QA_SYSTEM_PROMPT
    assert "Do not invent or infer unsupported details" in QA_SYSTEM_PROMPT
    assert "I don't know." in QA_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_user_id_convention_matches_ingestion():
    from eval.config import ExperimentConfig
    from eval.run_qa_experiment import evaluate_single_qa_entry

    entry = {
        "question_id": "conv-26_q1",
        "sample_id": "conv-26",
        "question": "What did Melanie plan?",
        "answer": "Adoption",
        "category": 1,
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {},
    }

    config = ExperimentConfig(run_name="test", retrieval_mode="flat")
    mock_retriever = MagicMock()
    mock_ret_result = MagicMock()
    mock_ret_result.final_memories = []
    mock_ret_result.memories = []
    mock_ret_result.candidate_count = 0
    mock_ret_result.routing_decision = None
    mock_ret_result.latency_ms = 10.0
    mock_retriever.retrieve_with_config = AsyncMock(return_value=mock_ret_result)

    mock_ollama = MagicMock()
    mock_ollama.complete_native = AsyncMock(return_value="Adoption")

    await evaluate_single_qa_entry(
        entry=entry,
        config=config,
        retriever=mock_retriever,
        ollama_service=mock_ollama,
    )

    mock_retriever.retrieve_with_config.assert_called_once()
    call_kwargs = mock_retriever.retrieve_with_config.call_args.kwargs
    assert call_kwargs["user_id"] == "locomo_eval_conv_26"


@pytest.mark.asyncio
async def test_evaluate_single_qa_entry_routing_decision_fields():
    from eval.config import ExperimentConfig
    from eval.run_qa_experiment import evaluate_single_qa_entry
    from retrieval.speaker_router import RoutingDecision

    entry = {
        "question_id": "conv-26_q1",
        "sample_id": "conv-26",
        "question": "What did Melanie plan?",
        "answer": "Adoption",
        "category": 1,
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {},
    }

    config = ExperimentConfig(run_name="test", retrieval_mode="adaptive")
    mock_retriever = MagicMock()
    mock_ret_result = MagicMock()
    mock_ret_result.final_memories = []
    mock_ret_result.memories = []
    mock_ret_result.candidate_count = 5
    mock_ret_result.routing_decision = RoutingDecision(mode="speaker", speakers=["Melanie"])
    mock_ret_result.latency_ms = 12.5
    mock_retriever.retrieve_with_config = AsyncMock(return_value=mock_ret_result)

    mock_ollama = MagicMock()
    mock_ollama.complete_native = AsyncMock(return_value="Adoption")

    res = await evaluate_single_qa_entry(
        entry=entry,
        config=config,
        retriever=mock_retriever,
        ollama_service=mock_ollama,
    )

    assert res.routing_mode == "speaker"
    assert res.routing_speakers == ["Melanie"]


