export QDRANT_MODE=local QDRANT_LOCAL_PATH=./local_qdrant_db
S="--stratified-sample 500 --sample-seed 42 --model qwen3.5:4b --concurrency 1"
Q="uv run python eval/run_qa_experiment.py"
$Q --run-name qa_v4_flat --mode flat $S
QDRANT_COLLECTION_NAME=locomo_eval_prefixed $Q --run-name qa_v4_flat_prefixed --mode flat $S
$Q --run-name qa_v4_soft_pred_w0.2 --mode soft --speaker-source predicted --speaker-weight 0.2 $S
$Q --run-name qa_v4_hard_pred --mode hard --speaker-source predicted $S
$Q --run-name qa_v4_hard_gold --mode hard --speaker-source gold $S
$Q --run-name qa_v4_adaptive_mixed_a0.5 --mode adaptive_mixed --speaker-source predicted --mixed-alpha 0.5 $S
