"""Unit tests for the experimentation and evaluation layer."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock, MagicMock

# ── sys.path setup for package imports ────────────────────────
import sys
from pathlib import Path
_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)

if "eval" in sys.modules and getattr(sys.modules["eval"], "__file__", None) is None:
    del sys.modules["eval"]

import eval

import pytest

from eval.aggregation import aggregate_results
from eval.config import ExperimentConfig
from eval.metrics import (
    compute_evidence_coverage_at_k,
    compute_hit_at_k,
    compute_mrr,
    evaluate_retrieval_query,
    extract_gold_evidence,
    match_provenance,
)
from eval.models import AggregatedEvaluationResult, RetrievalEvaluationResult
from eval.oracle import OracleSpeakerRouter, oracle_speakers_from_evidence
from eval.runner import ExperimentRunner
from retrieval.config import RetrievalConfig, RetrievalResult
from retrieval.retriever import MemoryRetriever
from retrieval.speaker_router import RoutingDecision
from storage.models import MemoryFact


def _make_fact(fact_id: str, source_msg_ids: list[str]) -> MemoryFact:
    """Helper to construct synthetic MemoryFact for testing."""
    return MemoryFact(
        id=fact_id,
        user_id="test_user",
        content=f"Fact content for {fact_id}",
        source_message_ids=source_msg_ids,
    )


# 1. Single-evidence Recall@K
def test_single_evidence_recall_at_k():
    gold = ["D1:3"]
    memories = [
        _make_fact("m1", ["D1:1"]),
        _make_fact("m2", ["D1:3"]),
        _make_fact("m3", ["D1:5"]),
    ]
    assert compute_hit_at_k(memories, gold, k=1) == 0.0
    assert compute_hit_at_k(memories, gold, k=2) == 1.0
    assert compute_hit_at_k(memories, gold, k=5) == 1.0


# 2. Multiple-evidence Recall@K
def test_multiple_evidence_recall_at_k():
    gold = ["D1:3", "D2:5"]
    memories = [
        _make_fact("m1", ["D1:1"]),
        _make_fact("m2", ["D2:5"]),
    ]
    assert compute_hit_at_k(memories, gold, k=1) == 0.0
    assert compute_hit_at_k(memories, gold, k=2) == 1.0


# 3. Full evidence coverage
def test_full_evidence_coverage():
    gold = ["D1:3", "D2:5"]
    memories_partial = [
        _make_fact("m1", ["D1:3"]),
        _make_fact("m2", ["D1:99"]),
    ]
    memories_full = [
        _make_fact("m1", ["D1:3"]),
        _make_fact("m2", ["D2:5"]),
    ]
    assert compute_evidence_coverage_at_k(memories_partial, gold, k=2) == 0.5
    assert compute_evidence_coverage_at_k(memories_full, gold, k=2) == 1.0


# 4. MRR
def test_mrr():
    gold = ["D1:3"]
    memories_rank1 = [_make_fact("m1", ["D1:3"])]
    memories_rank3 = [
        _make_fact("m1", ["D1:1"]),
        _make_fact("m2", ["D1:2"]),
        _make_fact("m3", ["D1:3"]),
    ]
    memories_none = [_make_fact("m1", ["D1:1"])]

    assert compute_mrr(memories_rank1, gold) == 1.0
    assert compute_mrr(memories_rank3, gold) == pytest.approx(1.0 / 3.0)
    assert compute_mrr(memories_none, gold) == 0.0


# 5. No-gold-evidence behavior
def test_no_gold_evidence_behavior():
    gold: list[str] = []
    memories = [_make_fact("m1", ["D1:3"])]

    assert compute_hit_at_k(memories, gold, k=5) is None
    assert compute_evidence_coverage_at_k(memories, gold, k=5) is None
    assert compute_mrr(memories, gold) is None


# 6. Missing provenance behavior
def test_missing_provenance_behavior():
    gold = ["D1:3"]
    mem_empty_provenance = _make_fact("m1", [])

    assert match_provenance(mem_empty_provenance.source_message_ids, gold) is False


# 7. Provenance intersection matching
def test_provenance_intersection_matching():
    gold = ["D1:4", "D2:1"]
    assert match_provenance(["D1:3", "D1:4"], gold) is True
    assert match_provenance(["D5:1"], gold) is False


# 8. Oracle single-speaker routing
def test_oracle_single_speaker_routing():
    router = OracleSpeakerRouter()
    turn_map = {"D1:3": "Caroline", "D1:4": "Caroline"}

    decision = router.route_from_evidence(["D1:3"], turn_map)
    assert decision.mode == "speaker"
    assert decision.speakers == ["Caroline"]


# 9. Oracle multi-speaker routing
def test_oracle_multi_speaker_routing():
    router = OracleSpeakerRouter()
    turn_map = {"D1:3": "Caroline", "D2:5": "Melanie"}

    decision = router.route_from_evidence(["D1:3", "D2:5"], turn_map)
    assert decision.mode == "speaker"
    assert decision.speakers == ["Caroline", "Melanie"]


# 10. Oracle total candidate budget
@pytest.mark.asyncio
async def test_oracle_total_candidate_budget():
    store = MagicMock()
    embedding_service = MagicMock()
    retriever = MemoryRetriever(store=store, embedding_service=embedding_service)

    # Mock _execute_semantic_scored and retrieve_bm25_scored to return mock candidates
    retriever._execute_semantic_scored = AsyncMock(
        side_effect=lambda query, user_id, top_k, speaker: [
            MagicMock(fact=_make_fact(f"sem_{speaker}_{i}", [f"D_{speaker}_{i}"]), score=0.9 - i * 0.01)
            for i in range(top_k)
        ]
    )
    retriever.retrieve_bm25_scored = AsyncMock(return_value=[])

    config = RetrievalConfig(
        mode="oracle",
        top_k=5,
        candidate_k=30,
        use_reranker=True,
        oracle_speakers=["Caroline", "Melanie"],
    )

    res = await retriever.retrieve_with_config(
        query="test query",
        user_id="locomo_eval_conv1",
        config=config,
    )

    # For 2 speakers with candidate_k=30, each speaker gets semantic_k = 15 candidates
    calls = retriever._execute_semantic_scored.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["top_k"] == 15
    assert calls[1].kwargs["top_k"] == 15
    # Total candidates fetched is 30, not 60
    assert res.candidate_count == 30


# 11. Query-level JSON serialization
def test_query_level_json_serialization():
    ret_res = RetrievalResult(
        memories=[_make_fact("m1", ["D1:3"])],
        retrieval_mode="oracle",
        routing_decision=RoutingDecision(mode="speaker", speakers=["Caroline"]),
        candidate_count=10,
        reranked=True,
        reranker_candidate_count=10,
        latency_ms=12.5,
    )

    eval_res = evaluate_retrieval_query(
        question_id="q1",
        category=2,
        gold_evidence_ids=["D1:3"],
        retrieval_result=ret_res,
        run_name="test_run",
        configured_budgets={"top_k": 5, "candidate_k": 10},
    )

    d = eval_res.to_dict()
    assert d["question_id"] == "q1"
    assert d["recall_at_5"] == 1.0

    json_str = eval_res.to_jsonl()
    loaded = json.loads(json_str)
    assert loaded["run_name"] == "test_run"
    assert loaded["retrieval_mode"] == "oracle"


# 12. Aggregation
def test_aggregation():
    r1 = RetrievalEvaluationResult(
        question_id="q1",
        category=1,
        retrieval_mode="flat",
        gold_evidence_ids=["D1:1"],
        retrieved_memory_ids=["m1"],
        retrieved_source_message_ids=["D1:1"],
        recall_at_5=1.0,
        mrr=1.0,
        latency_ms=10.0,
        candidate_count=20,
        run_name="test",
    )
    r2 = RetrievalEvaluationResult(
        question_id="q2",
        category=1,
        retrieval_mode="flat",
        gold_evidence_ids=["D1:2"],
        retrieved_memory_ids=["m2"],
        retrieved_source_message_ids=["D1:99"],
        recall_at_5=0.0,
        mrr=0.0,
        latency_ms=20.0,
        candidate_count=20,
        run_name="test",
    )

    agg = aggregate_results([r1, r2])
    assert agg.total_queries == 2
    assert agg.usable_gold_queries == 2
    assert agg.mean_recall_at_5 == 0.5
    assert agg.mean_mrr == 0.5
    assert agg.mean_latency_ms == 15.0
    assert agg.median_latency_ms == 15.0


# 13. Category aggregation
def test_category_aggregation():
    r1 = RetrievalEvaluationResult(
        question_id="q1",
        category=1,  # Single-hop
        retrieval_mode="flat",
        gold_evidence_ids=["D1:1"],
        retrieved_memory_ids=["m1"],
        retrieved_source_message_ids=["D1:1"],
        recall_at_5=1.0,
        run_name="test",
    )
    r2 = RetrievalEvaluationResult(
        question_id="q2",
        category=2,  # Temporal
        retrieval_mode="flat",
        gold_evidence_ids=["D1:2"],
        retrieved_memory_ids=["m2"],
        retrieved_source_message_ids=["D1:2"],
        recall_at_5=1.0,
        run_name="test",
    )

    agg = aggregate_results([r1, r2])
    assert "1" in agg.by_category
    assert "2" in agg.by_category
    assert agg.by_category["1"].category_label == "Single-hop"
    assert agg.by_category["2"].category_label == "Temporal"


# 14. Single vs cross-speaker split
def test_single_vs_cross_speaker_split():
    turn_map = {
        "q1": {"D1:1": "Caroline"},
        "q2": {"D1:1": "Caroline", "D2:1": "Melanie"},
    }

    r1 = RetrievalEvaluationResult(
        question_id="q1",
        category=1,
        retrieval_mode="oracle",
        gold_evidence_ids=["D1:1"],
        retrieved_memory_ids=["m1"],
        retrieved_source_message_ids=["D1:1"],
        recall_at_5=1.0,
        run_name="test",
    )
    r2 = RetrievalEvaluationResult(
        question_id="q2",
        category=3,
        retrieval_mode="oracle",
        gold_evidence_ids=["D1:1", "D2:1"],
        retrieved_memory_ids=["m2"],
        retrieved_source_message_ids=["D1:1"],
        recall_at_5=1.0,
        run_name="test",
    )

    agg = aggregate_results([r1, r2], turn_speaker_maps=turn_map)
    assert agg.single_speaker_summary["total_queries"] == 1
    assert agg.cross_speaker_summary["total_queries"] == 1


# 15. Configuration serialization
def test_configuration_serialization():
    cfg = ExperimentConfig(
        run_name="exp1",
        retrieval_mode="adaptive",
        semantic_k=30,
        bm25_k=30,
        candidate_k=30,
        top_k=10,
        use_reranker=True,
    )
    d = cfg.to_dict()
    reconstructed = ExperimentConfig.from_dict(d)
    assert reconstructed.run_name == "exp1"
    assert reconstructed.retrieval_mode == "adaptive"
    assert reconstructed.candidate_k == 30


# 16. All five modes are representable
def test_all_five_modes_are_representable():
    modes = ["flat", "hard", "soft", "adaptive", "oracle"]
    for mode in modes:
        cfg = ExperimentConfig(retrieval_mode=mode)
        ret_cfg = cfg.to_retrieval_config()
        assert ret_cfg.mode == mode


# 17. Candidate budget fields are explicitly recorded
def test_candidate_budget_fields_explicitly_recorded():
    ret_res = RetrievalResult(
        memories=[_make_fact("m1", ["D1:3"])],
        retrieval_mode="adaptive",
        candidate_count=28,
        reranked=False,
    )
    eval_res = evaluate_retrieval_query(
        question_id="q1",
        category=1,
        gold_evidence_ids=["D1:3"],
        retrieval_result=ret_res,
        configured_budgets={"top_k": 10, "semantic_k": 30, "bm25_k": 30, "candidate_k": 30},
    )

    assert eval_res.candidate_count == 28
    assert eval_res.configured_budgets["candidate_k"] == 30


# 18. Reranker metadata is recorded
def test_reranker_metadata_is_recorded():
    ret_res = RetrievalResult(
        memories=[_make_fact("m1", ["D1:3"])],
        retrieval_mode="adaptive",
        candidate_count=30,
        reranked=True,
        reranker_candidate_count=30,
    )
    eval_res = evaluate_retrieval_query(
        question_id="q1",
        category=1,
        gold_evidence_ids=["D1:3"],
        retrieval_result=ret_res,
    )

    assert eval_res.reranked is True
    assert eval_res.reranker_candidate_count == 30


# 19. Hard and Soft mode execution in ExperimentRunner
@pytest.mark.asyncio
async def test_runner_hard_and_soft_mode_execution():
    qa_entry = {
        "question_id": "q1",
        "category": 1,
        "question": "What did Alice say?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1", "D2:2"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:2": "Bob"},
    }
    fact_a = _make_fact("m1", ["D1:1"])
    fact_a.metadata = {"speaker": "Alice"}
    fact_b = _make_fact("m2", ["D2:2"])
    fact_b.metadata = {"speaker": "Bob"}

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[fact_a, fact_b],
        retrieval_mode="hard",
        candidate_count=2,
        top_k=10,
    )

    runner_hard = ExperimentRunner(ExperimentConfig(retrieval_mode="hard"))
    results, agg = await runner_hard.run_evaluation([qa_entry], mock_retriever)

    assert len(results) == 1
    call_args = mock_retriever.retrieve_with_config.call_args[1]
    cfg = call_args["config"]
    assert cfg.mode == "hard"
    assert set(cfg.hard_speakers) == {"Alice", "Bob"}

    runner_soft = ExperimentRunner(ExperimentConfig(retrieval_mode="soft"))
    mock_retriever.retrieve_with_config.return_value.retrieval_mode = "soft"
    results, agg = await runner_soft.run_evaluation([qa_entry], mock_retriever)

    call_args = mock_retriever.retrieve_with_config.call_args[1]
    cfg = call_args["config"]
    assert cfg.mode == "soft"
    assert set(cfg.soft_speakers) == {"Alice", "Bob"}


# 20. Evaluation horizon computes Recall through K=100 from 100 memories when top_k=10
def test_evaluation_metrics_k_100_horizon():
    # 100 memories, gold evidence is at position 25
    memories = [_make_fact(f"m_{i}", [f"D1:{i}"]) for i in range(1, 101)]
    gold = ["D1:25"]

    ret_res = RetrievalResult(
        memories=memories,
        retrieval_mode="flat",
        candidate_count=100,
        top_k=10,
    )

    eval_res = evaluate_retrieval_query(
        question_id="q1",
        category=1,
        gold_evidence_ids=gold,
        retrieval_result=ret_res,
    )

    # Gold at rank 25 -> Hit@5 = 0, Hit@10 = 0, Hit@20 = 0, Hit@30 = 1, Hit@50 = 1, Hit@100 = 1
    assert eval_res.recall_at_5 == 0.0
    assert eval_res.recall_at_10 == 0.0
    assert eval_res.recall_at_20 == 0.0
    assert eval_res.recall_at_30 == 1.0
    assert eval_res.recall_at_50 == 1.0
    assert eval_res.recall_at_100 == 1.0
    assert eval_res.final_retrieved_memory_ids == [f"m_{i}" for i in range(1, 11)]


# 21. CLI argument parsing and config mapping
def test_cli_arg_parser_and_config_mapping():
    from eval.run_experiment import parse_args_to_config

    args = [
        "--run-name", "test_experiment",
        "--mode", "adaptive",
        "--semantic-k", "20",
        "--bm25-k", "15",
        "--candidate-k", "30",
        "--evaluation-k", "50",
        "--top-k", "10",
        "--reranker", "on",
    ]
    cfg, raw_args = parse_args_to_config(args)

    assert cfg.run_name == "test_experiment"
    assert cfg.retrieval_mode == "adaptive"
    assert cfg.semantic_k == 20
    assert cfg.bm25_k == 15
    assert cfg.candidate_k == 30
    assert cfg.evaluation_k == 50
    assert cfg.top_k == 10
    assert cfg.use_reranker is True


# 22. CLI main_async execution with mocked retriever
@pytest.mark.asyncio
async def test_cli_main_async_execution(tmp_path):
    from unittest.mock import patch
    from eval.run_experiment import main_async

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[_make_fact("m1", ["D1:1"])],
        retrieval_mode="flat",
        candidate_count=1,
        top_k=10,
    )

    args = [
        "--run-name", "smoke_test_run",
        "--mode", "flat",
        "--top-k", "10",
        "--limit", "1",
        "--output-dir", str(tmp_path),
    ]

    with patch("eval.run_experiment.create_retriever_from_settings", return_value=mock_retriever):
        code = await main_async(args)

    assert code == 0
    assert (tmp_path / "smoke_test_run.jsonl").exists()
    assert (tmp_path / "smoke_test_run_summary.json").exists()


# 23. Direct LoCoMo ingestion payload contract
def test_direct_locomo_ingestion_payload_contract():
    import sys
    from pathlib import Path
    eval_dir = str(Path(__file__).resolve().parent.parent)
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from ingest_locomo import extract_turns

    sample_id = "conv-26"
    conv_data = {
        "speaker_a": "Caroline",
        "speaker_b": "Melanie",
        "session_1": [
            {
                "dia_id": "D1:3",
                "speaker": "Caroline",
                "text": "Hello Melanie, I went to Paris yesterday.",
            }
        ],
        "session_1_date_time": "10:37 am on 27 June, 2023",
    }
    turns = extract_turns(conv_data)
    assert len(turns) == 1
    turn = turns[0]

    user_id = f"locomo_eval_{sample_id.replace('-', '_')}"

    # Build payload using same logic as ingest_locomo.py
    source_timestamp = "2023-06-27T10:37:00+00:00"
    payload = {
        "id": "test-uuid",
        "user_id": user_id,
        "session_id": turn["session_id"],
        "content": turn["text"],
        "source_message_ids": [turn["dia_id"]],
        "metadata": {
            "speaker": turn["speaker"],
            "source_session_id": turn["session_id"],
            "source_timestamp": source_timestamp,
            "speaker_a": turn["speaker_a"],
            "speaker_b": turn["speaker_b"],
        },
        "sample_id": sample_id,
        "conversation_idx": 0,
        **turn,
    }

    # Verify key MemoryFact payload fields
    assert payload["user_id"] == "locomo_eval_conv_26"
    assert payload["session_id"] == "session_1"
    assert payload["content"] == "Hello Melanie, I went to Paris yesterday."
    assert payload["text"] == payload["content"]
    assert payload["source_message_ids"] == ["D1:3"]
    assert payload["metadata"]["speaker"] == "Caroline"

    # Verify reconstruction into a valid MemoryFact instance (as used by storage / retrieval layer)
    fact = MemoryFact(**payload)
    assert fact.user_id == "locomo_eval_conv_26"
    assert fact.user_id != ""
    assert fact.source_message_ids == ["D1:3"]
    assert fact.content == "Hello Melanie, I went to Paris yesterday."
    assert fact.metadata["speaker"] == "Caroline"


# 24. ExperimentRunner progress reporting
@pytest.mark.asyncio
async def test_runner_progress_reporting():
    qa_entry = {
        "question_id": "q1",
        "category": 1,
        "question": "What did Alice say?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {"D1:1": "Alice"},
    }
    fact = _make_fact("m1", ["D1:1"])

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[fact],
        retrieval_mode="flat",
        candidate_count=1,
        top_k=10,
    )

    runner_progress = ExperimentRunner(ExperimentConfig(retrieval_mode="flat"), show_progress=True)
    results_p, agg_p = await runner_progress.run_evaluation([qa_entry], mock_retriever)
    assert len(results_p) == 1

    runner_no_progress = ExperimentRunner(ExperimentConfig(retrieval_mode="flat"), show_progress=False)
    results_np, agg_np = await runner_no_progress.run_evaluation([qa_entry], mock_retriever)
    assert len(results_np) == 1


# 25. Invalid concurrency rejection
def test_invalid_concurrency_rejection():
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        ExperimentRunner(ExperimentConfig(), concurrency=0)
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        ExperimentRunner(ExperimentConfig(), concurrency=-5)

    from eval.run_experiment import parse_args_to_config
    with pytest.raises(SystemExit):
        parse_args_to_config(["--concurrency", "0"])


# 26. Concurrent evaluation produces identical ordering and metrics as sequential
@pytest.mark.asyncio
async def test_concurrent_evaluation_equivalence_and_ordering(tmp_path):
    import asyncio
    import random

    qa_entries = [
        {
            "question_id": f"q{i}",
            "category": (i % 3) + 1,
            "question": f"Question {i}?",
            "sample_id": f"sample-{i}",
            "gold_evidence_ids": [f"D{i}:1"],
            "turn_speaker_map": {f"D{i}:1": f"Speaker_{i}"},
        }
        for i in range(10)
    ]

    mock_retriever = MagicMock()

    async def mock_retrieve(query: str, user_id: str, config: Any) -> RetrievalResult:
        # Simulate variable network latency to scramble completion order
        await asyncio.sleep(random.uniform(0.001, 0.01))
        q_idx = int(query.split()[1].replace("?", ""))
        return RetrievalResult(
            memories=[_make_fact(f"m_{q_idx}", [f"D{q_idx}:1"])],
            retrieval_mode="flat",
            candidate_count=1,
            top_k=10,
            latency_ms=10.0 + q_idx,
        )

    mock_retriever.retrieve_with_config = AsyncMock(side_effect=mock_retrieve)

    cfg = ExperimentConfig(run_name="concurrency_test", retrieval_mode="flat")

    # Sequential run
    runner_seq = ExperimentRunner(cfg, concurrency=1, show_progress=False)
    seq_jsonl = tmp_path / "seq.jsonl"
    seq_summary = tmp_path / "seq_summary.json"
    seq_results, seq_agg = await runner_seq.run_evaluation(
        qa_entries, mock_retriever, jsonl_output_path=seq_jsonl, summary_output_path=seq_summary
    )

    # Concurrent run
    runner_conc = ExperimentRunner(cfg, concurrency=4, show_progress=False)
    conc_jsonl = tmp_path / "conc.jsonl"
    conc_summary = tmp_path / "conc_summary.json"
    conc_results, conc_agg = await runner_conc.run_evaluation(
        qa_entries, mock_retriever, jsonl_output_path=conc_jsonl, summary_output_path=conc_summary
    )

    # Verify length
    assert len(seq_results) == len(conc_results) == 10

    # Verify deterministic question_id order
    seq_ids = [r.question_id for r in seq_results]
    conc_ids = [r.question_id for r in conc_results]
    assert seq_ids == conc_ids == [f"q{i}" for i in range(10)]

    # Verify identical per-question metrics
    for r_seq, r_conc in zip(seq_results, conc_results):
        assert r_seq.question_id == r_conc.question_id
        assert r_seq.recall_at_5 == r_conc.recall_at_5
        assert r_seq.mrr == r_conc.mrr
        assert r_seq.latency_ms == r_conc.latency_ms

    # Verify aggregate equality
    assert seq_agg.total_queries == conc_agg.total_queries
    assert seq_agg.mean_recall_at_5 == conc_agg.mean_recall_at_5
    assert seq_agg.mean_mrr == conc_agg.mean_mrr
    assert seq_agg.mean_latency_ms == conc_agg.mean_latency_ms

    # Verify JSONL output line-by-line equality
    with open(seq_jsonl, "r", encoding="utf-8") as f:
        seq_lines = f.readlines()
    with open(conc_jsonl, "r", encoding="utf-8") as f:
        conc_lines = f.readlines()
    assert seq_lines == conc_lines


# 27. Hard speaker isolation wiring and single/cross speaker derivation
@pytest.mark.asyncio
async def test_hard_speaker_isolation_single_and_cross_speaker_derivation():
    single_spk_entry = {
        "question_id": "q_single",
        "category": 1,
        "question": "What did Alice say?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:1": "Bob"},
    }
    cross_spk_entry = {
        "question_id": "q_cross",
        "category": 3,
        "question": "What did Alice and Bob discuss?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1; D2:1"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:1": "Bob"},
    }

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[_make_fact("m1", ["D1:1"])],
        retrieval_mode="hard",
        candidate_count=1,
        top_k=10,
    )

    runner = ExperimentRunner(ExperimentConfig(retrieval_mode="hard"))

    # Test single speaker gold evidence
    await runner.run_evaluation([single_spk_entry], mock_retriever)
    call_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert call_cfg.mode == "hard"
    assert call_cfg.hard_speakers == ["Alice"]

    # Test cross speaker gold evidence
    await runner.run_evaluation([cross_spk_entry], mock_retriever)
    call_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert call_cfg.mode == "hard"
    assert set(call_cfg.hard_speakers) == {"Alice", "Bob"}


@pytest.mark.asyncio
async def test_flat_and_adaptive_modes_do_not_use_gold_speaker_filtering():
    qa_entry = {
        "question_id": "q1",
        "category": 1,
        "question": "What is the weather?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:1": "Bob"},
    }

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[_make_fact("m1", ["D1:1"])],
        retrieval_mode="flat",
        candidate_count=1,
        top_k=10,
    )

    runner_flat = ExperimentRunner(ExperimentConfig(retrieval_mode="flat"))
    await runner_flat.run_evaluation([qa_entry], mock_retriever)
    flat_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert flat_cfg.mode == "flat"
    assert flat_cfg.hard_speakers is None
    assert flat_cfg.soft_speakers is None
    assert flat_cfg.speaker is None
    assert flat_cfg.oracle_speakers is None

    mock_retriever.retrieve_with_config.return_value.retrieval_mode = "adaptive"
    runner_adaptive = ExperimentRunner(ExperimentConfig(retrieval_mode="adaptive"))
    await runner_adaptive.run_evaluation([qa_entry], mock_retriever)
    adaptive_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert adaptive_cfg.mode == "adaptive"
    assert adaptive_cfg.hard_speakers is None
    assert adaptive_cfg.soft_speakers is None
    assert adaptive_cfg.speaker is None
    assert adaptive_cfg.oracle_speakers is None


@pytest.mark.asyncio
async def test_soft_speaker_evaluation_wiring():
    single_spk_entry = {
        "question_id": "q_single",
        "category": 1,
        "question": "What did Alice say?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:1": "Bob"},
    }
    cross_spk_entry = {
        "question_id": "q_cross",
        "category": 3,
        "question": "What did Alice and Bob discuss?",
        "sample_id": "sample-1",
        "gold_evidence_ids": ["D1:1; D2:1"],
        "turn_speaker_map": {"D1:1": "Alice", "D2:1": "Bob"},
    }

    mock_retriever = AsyncMock()
    mock_retriever.retrieve_with_config.return_value = RetrievalResult(
        memories=[_make_fact("m1", ["D1:1"])],
        retrieval_mode="soft",
        candidate_count=1,
        top_k=10,
    )

    runner = ExperimentRunner(ExperimentConfig(retrieval_mode="soft"))

    # 1. Single-speaker Soft -> soft_speakers == ["Alice"]
    await runner.run_evaluation([single_spk_entry], mock_retriever)
    call_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert call_cfg.mode == "soft"
    assert call_cfg.soft_speakers == ["Alice"]
    assert call_cfg.hard_speakers is None
    assert call_cfg.speaker is None

    # 2. Cross-speaker Soft -> contains both Alice and Bob
    await runner.run_evaluation([cross_spk_entry], mock_retriever)
    call_cfg = mock_retriever.retrieve_with_config.call_args[1]["config"]
    assert call_cfg.mode == "soft"
    assert set(call_cfg.soft_speakers) == {"Alice", "Bob"}

    # 3. soft_speakers is not hard_speakers
    assert call_cfg.soft_speakers != call_cfg.hard_speakers
    assert call_cfg.hard_speakers is None


@pytest.mark.asyncio
async def test_soft_mode_does_not_apply_qdrant_speaker_filtering():
    mock_store = AsyncMock()
    mock_store.search_scored.return_value = []
    mock_store.list.return_value = []

    mock_embedding = AsyncMock()
    mock_embedding.embed.return_value = [0.1] * 1536

    retriever = MemoryRetriever(
        store=mock_store,
        embedding_service=mock_embedding,
        top_k=5,
    )

    soft_config = RetrievalConfig(mode="soft", soft_speakers=["Alice", "Bob"])
    await retriever.retrieve_with_config(
        query="test query",
        user_id="test_user",
        config=soft_config,
    )

    # In soft mode, candidate search in vector store should be called with speaker=None (no hard filter)
    assert mock_store.search_scored.call_count >= 1
    for call in mock_store.search_scored.call_args_list:
        assert call.kwargs.get("speaker") is None

    mock_store.reset_mock()

    hard_config = RetrievalConfig(mode="hard", hard_speakers=["Alice", "Bob"])
    await retriever.retrieve_with_config(
        query="test query",
        user_id="test_user",
        config=hard_config,
    )

    # In hard mode, candidate search in vector store should pass speaker filter
    assert mock_store.search_scored.call_count >= 1
    for call in mock_store.search_scored.call_args_list:
        assert call.kwargs.get("speaker") == ["Alice", "Bob"]


def test_extract_gold_evidence_malformed_locomo_strings():
    assert extract_gold_evidence({"gold_evidence_ids": ["D8:6; D9:17"]}) == ["D8:6", "D9:17"]
    assert extract_gold_evidence({"gold_evidence_ids": ["D9:1 D4:4 D4:6"]}) == ["D9:1", "D4:4", "D4:6"]
    assert extract_gold_evidence({"gold_evidence_ids": ["D30:05"]}) == ["D30:05"]
