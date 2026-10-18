#!/usr/bin/env bash
# run_eval_v3.sh - Executes the v3 retrieval experiments and bootstrap statistics.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Log file stored in repo root
LOG_FILE="$REPO_ROOT/eval_v3.log"
# Clear or start fresh log with header
echo "=== Evaluation V3 Run Started at $(date) ===" | tee "$LOG_FILE"

# Environment configuration
export QDRANT_MODE="${QDRANT_MODE:-local}"
export QDRANT_LOCAL_PATH="${QDRANT_LOCAL_PATH:-./local_qdrant_db}"

OUT="eval/results/v3"
mkdir -p "$OUT"

# Note on parallelism:
# When using QDRANT_MODE=local, embedded Qdrant exclusively locks the storage directory,
# so multiple OS processes cannot access local_qdrant_db concurrently.
# Parallelism is therefore handled within each run via --concurrency 4.
COMMON=(--top-k 10 --evaluation-k 100 --concurrency 4 --output-dir "$OUT")

run_exp() {
    local name="$1"
    shift
    echo "" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting run: $name" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    uv run python -m eval.run_experiment --run-name "$name" "$@" "${COMMON[@]}" 2>&1 | tee -a "$LOG_FILE"
}

# 1. Baseline (no speaker info)
run_exp "flat" --mode flat

# 2. Gold-speaker filter (upper bound, leaks gold)
run_exp "hard_gold" --mode hard --speaker-source gold

# 3. Practical hard (query-only router; falls back to flat if no name found)
run_exp "hard_pred" --mode hard --speaker-source predicted

# 4. Practical soft
run_exp "soft_pred" --mode soft --speaker-source predicted --speaker-weight 0.1

# 5. Controls
run_exp "hard_wrong" --mode hard --speaker-source wrong
run_exp "hard_random" --mode hard --speaker-source random --speaker-seed 0

# 6. Leaked soft, for comparison with old baseline
run_exp "soft_gold" --mode soft --speaker-source gold --speaker-weight 0.1

echo "" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running Paired Bootstrap Statistics..." | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

B=(uv run python eval/paired_bootstrap_retrieval.py)
for M in recall_at_10 mrr; do
    echo "" | tee -a "$LOG_FILE"
    echo "--- Metric: $M ---" | tee -a "$LOG_FILE"
    "${B[@]}" "$OUT/flat.jsonl" "$OUT/soft_pred.jsonl"  --metric "$M" 2>&1 | tee -a "$LOG_FILE"
    "${B[@]}" "$OUT/flat.jsonl" "$OUT/hard_pred.jsonl"  --metric "$M" 2>&1 | tee -a "$LOG_FILE"
    "${B[@]}" "$OUT/flat.jsonl" "$OUT/hard_gold.jsonl"  --metric "$M" 2>&1 | tee -a "$LOG_FILE"
    "${B[@]}" "$OUT/flat.jsonl" "$OUT/hard_wrong.jsonl" --metric "$M" 2>&1 | tee -a "$LOG_FILE"
    "${B[@]}" "$OUT/hard_random.jsonl" "$OUT/hard_gold.jsonl" --metric "$M" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== Evaluation V3 Run Completed at $(date) ===" | tee -a "$LOG_FILE"
echo "Log file saved to: $LOG_FILE"
