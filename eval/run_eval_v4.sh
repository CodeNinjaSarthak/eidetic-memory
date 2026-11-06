#!/usr/bin/env bash
# ==============================================================================
# LoCoMo Evaluation v4 Full Execution Script
# DO NOT EXECUTE DIRECTLY WITHOUT EXPLICIT USER CONFIRMATION (per evaluation rules)
#
# Candidate settings are identical to v3: top_k=10, evaluation_k=100.
# Sem/BM25 default weights: 0.5 / 0.5 unless explicitly ablated.
# ==============================================================================

set -euo pipefail

export QDRANT_MODE="${QDRANT_MODE:-local}"

COMMON="--top-k 10 --evaluation-k 100 --semantic-k 100 --bm25-k 100 --candidate-k 100 --concurrency 4 --output-dir eval/results/v4"
mkdir -p eval/results/v4

# ------------------------------------------------------------------------------
# 1. Adaptive and Oracle Rerun (same config as v3)
# ------------------------------------------------------------------------------
# Question: What is the upper bound (oracle) and baseline dynamic router performance under the standard candidate budget?
python3 eval/src/eval/run_experiment.py --mode adaptive --speaker-source predicted --run-name adaptive_pred ${COMMON}

# Question: What is the theoretical maximum retrieval upper bound when evidence speakers are known a priori?
python3 eval/src/eval/run_experiment.py --mode oracle --speaker-source gold --run-name oracle_gold ${COMMON}


# ------------------------------------------------------------------------------
# 2. Reranker & Temporal Baselines / Combinations
# ------------------------------------------------------------------------------
# Question: Does cross-encoder neural reranking boost soft speaker conditioning?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --reranker on --run-name soft_pred_reranker ${COMMON}

# Question: Does session-level temporal decay complement soft speaker conditioning?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --temporal-weight 0.1 --run-name soft_pred_temporal_0.1 ${COMMON}

# Question: What is the standalone effect of neural reranking on unconstrained flat retrieval?
python3 eval/src/eval/run_experiment.py --mode flat --reranker on --run-name flat_reranker ${COMMON}

# Question: What is the standalone effect of session temporal weighting on unconstrained flat retrieval?
python3 eval/src/eval/run_experiment.py --mode flat --temporal-weight 0.1 --run-name flat_temporal_0.1 ${COMMON}


# ------------------------------------------------------------------------------
# 3. Dense vs BM25 vs Hybrid Ablations & Recency
# Note on Recency baseline: Pure recency (ranking turns purely by descending timestamp/turn index)
# does NOT exist as a standalone mode in the retriever; --temporal-weight scores distance to query anchor.
# To add pure recency, implement a recency sort mode in MemoryRetriever sorting facts by source_timestamp desc.
# ------------------------------------------------------------------------------
# Question: How does pure lexical search perform without semantic embeddings?
python3 eval/src/eval/run_experiment.py --mode flat --semantic-weight 0.0 --bm25-weight 1.0 --run-name flat_bm25_only ${COMMON}

# Question: How does pure dense semantic search perform without lexical matching?
python3 eval/src/eval/run_experiment.py --mode flat --semantic-weight 1.0 --bm25-weight 0.0 --run-name flat_dense_only ${COMMON}

# Question: What is the standard hybrid baseline performance (semantic 0.5 + bm25 0.5)?
python3 eval/src/eval/run_experiment.py --mode flat --semantic-weight 0.5 --bm25-weight 0.5 --run-name flat_hybrid ${COMMON}


# ------------------------------------------------------------------------------
# 4. Speaker-Weight Ablation for Soft Predicted Mode
# ------------------------------------------------------------------------------
# Question: Does soft speaker conditioning at weight 0.0 reduce exactly to flat retrieval?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --speaker-weight 0.0 --run-name soft_pred_w0.0 ${COMMON}

# Question: Is a light speaker prior (weight 0.05) sufficient to guide ranking without suppressing cross-speaker facts?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --speaker-weight 0.05 --run-name soft_pred_w0.05 ${COMMON}

# Question: What is the retrieval performance at moderate soft speaker weight (0.1)?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --speaker-weight 0.1 --run-name soft_pred_w0.1 ${COMMON}

# Question: What is the retrieval performance at the default soft speaker weight (0.2)?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --speaker-weight 0.2 --run-name soft_pred_w0.2 ${COMMON}

# Question: Does aggressive soft speaker weighting (0.5) over-filter and hurt Cat5/cross-speaker recall?
python3 eval/src/eval/run_experiment.py --mode soft --speaker-source predicted --speaker-weight 0.5 --run-name soft_pred_w0.5 ${COMMON}


# ------------------------------------------------------------------------------
# 5. Reranker on/off for Best Practical Method (adaptive_mixed)
# ------------------------------------------------------------------------------
# Question: How does the best practical routed method perform without a reranker?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.7 --reranker off --run-name adaptive_mixed_a0.7_reranker_off ${COMMON}

# Question: Does cross-encoder reranking further boost the fused candidates from adaptive_mixed?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.7 --reranker on --run-name adaptive_mixed_a0.7_reranker_on ${COMMON}


# ------------------------------------------------------------------------------
# 6. Controls and Practical Mixed Routed Methods
# ------------------------------------------------------------------------------
# Question: What retrieval performance is achieved when candidate pool size is halved without speaker information (B1 control)?
python3 eval/src/eval/run_experiment.py --mode hard --speaker-source pool_matched --speaker-seed 42 --run-name hard_pool_matched ${COMMON}

# Question: How does balanced (50% speaker, 50% flat) allocation perform across categories (B2 mixed)?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.5 --run-name adaptive_mixed_a0.5 ${COMMON}

# Question: How does standard (70% speaker, 30% flat) allocation balance Cat1-4 gains with Cat5 safety?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.7 --run-name adaptive_mixed_a0.7 ${COMMON}

# Question: How does aggressive (90% speaker, 10% flat) allocation perform?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.9 --run-name adaptive_mixed_a0.9 ${COMMON}

# Question: Does linguistic query hedging (Cat5-aware query heuristic) prevent Cat5 collapse without gold leakage?
python3 eval/src/eval/run_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.7 --mixed-strategy cat5_hedged --run-name adaptive_mixed_a0.7_hedged ${COMMON}


# ------------------------------------------------------------------------------
# 7. Speaker-Prefixed Flat Baseline (Ingestion & Eval)
# ------------------------------------------------------------------------------
# Question: How to ingest turns with 'Speaker: text' prefix into a separate collection without touching locomo_eval?
# RUN ONCE (Ingestion): python3 eval/ingest_locomo.py --collection locomo_eval_prefixed --prefix-speaker

# Question: Does prepending speaker name directly into document text match structured speaker routing?
QDRANT_COLLECTION_NAME=locomo_eval_prefixed python3 eval/src/eval/run_experiment.py --mode flat --run-name flat_speaker_prefixed ${COMMON}


# ------------------------------------------------------------------------------
# 8. Controlled QA Generation Experiments (Ollama)
# Fixed Generator Model: qwen3.5:4b (DEFAULT_MODEL in eval.qa_generator)
# Fixed Prompt: QA_SYSTEM_PROMPT in eval.qa_generator
# Context Format: format_qa_context() displaying Speaker and Conversation date/time
# Includes Cat 5 Adversarial-Resistance metric and Adversarial-Answer-Match metric.
# ------------------------------------------------------------------------------
# Question: What is end-to-end QA accuracy (EM, Token F1, Cat5 resistance) under flat retrieval?
python3 eval/src/eval/run_qa_experiment.py --mode flat --top-k 10 --model qwen3.5:4b --run-name qa_flat --output-dir eval/results/v4

# Question: What is end-to-end QA accuracy when soft speaker weighting is used?
python3 eval/src/eval/run_qa_experiment.py --mode soft --speaker-source predicted --top-k 10 --model qwen3.5:4b --run-name qa_soft_pred --output-dir eval/results/v4

# Question: What is end-to-end QA accuracy under hard speaker filtering (revealing Cat5 collapse in downstream answers)?
python3 eval/src/eval/run_qa_experiment.py --mode hard --speaker-source predicted --top-k 10 --model qwen3.5:4b --run-name qa_hard_pred --output-dir eval/results/v4

# Question: What is end-to-end QA accuracy under the practical adaptive_mixed method?
python3 eval/src/eval/run_qa_experiment.py --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.7 --top-k 10 --model qwen3.5:4b --run-name qa_adaptive_mixed --output-dir eval/results/v4

# Question: What is the downstream QA upper bound when gold evidence speakers are known?
python3 eval/src/eval/run_qa_experiment.py --mode hard --speaker-source gold --top-k 10 --model qwen3.5:4b --run-name qa_hard_gold --output-dir eval/results/v4


# ------------------------------------------------------------------------------
# 9. Paired Bootstrap Hypothesis Testing vs Flat (Recall@10, MRR, Overall & Per-Cat, plus Cross-Speaker)
# ------------------------------------------------------------------------------
# Question: Is soft_pred significantly better than flat on R@10 overall and per category?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/soft_pred_w0.2.jsonl --metric recall_at_10

# Question: Is soft_pred significantly better than flat on MRR?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/soft_pred_w0.2.jsonl --metric mrr

# Question: Does soft_pred maintain or improve performance on cross-speaker queries (n=86)?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/soft_pred_w0.2.jsonl --metric recall_at_10 --cross-speaker

# Question: Does adaptive_mixed (alpha=0.7) significantly improve R@10 over flat without collapsing Cat5?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/adaptive_mixed_a0.7.jsonl --metric recall_at_10

# Question: Does adaptive_mixed (alpha=0.7) significantly improve MRR over flat?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/adaptive_mixed_a0.7.jsonl --metric mrr

# Question: How does adaptive_mixed (alpha=0.7) perform on the cross-speaker subset (n=86)?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/adaptive_mixed_a0.7.jsonl --metric recall_at_10 --cross-speaker

# Question: How does linguistic hedging in adaptive_mixed affect overall and Cat5 R@10 vs flat?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/adaptive_mixed_a0.7_hedged.jsonl --metric recall_at_10

# Question: Does the pool-matched control differ significantly from flat (confirming pool reduction alone does not explain gains)?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/hard_pool_matched.jsonl --metric recall_at_10

# Question: Does speaker prefixing match or exceed structured routing vs flat on R@10?
python3 eval/paired_bootstrap_retrieval.py eval/results/v4/flat_hybrid.jsonl eval/results/v4/flat_speaker_prefixed.jsonl --metric recall_at_10
