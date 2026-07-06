#!/bin/bash
# Wait for C_stage1 training (PID $TRAIN_PID) to finish, then run cm_test eval
set -e

TRAIN_PID="${1:-2528628}"
GT_FILE="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/test/test.json"

cd /home1/irteam/Qwen2Audio-GRPO

# 1. Wait for training to finish
echo "[$(date '+%H:%M:%S')] Waiting for training PID $TRAIN_PID..."
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 60
done
echo "[$(date '+%H:%M:%S')] Training PID $TRAIN_PID finished."

# 2. Find latest C_stage1 checkpoint
sleep 10  # let filesystem flush
LATEST_CKPT=$(ls -1dt /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_amr_C_stage1/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$LATEST_CKPT" ] || [ ! -f "$LATEST_CKPT" ]; then
    echo "ERROR: No checkpoint found under Tuned/grpo_amr_C_stage1/*/checkpoint_0.pth"
    exit 1
fi
echo "[$(date '+%H:%M:%S')] Found checkpoint: $LATEST_CKPT"

# 3. Run cm_test eval
export CKPT_PATH="$LATEST_CKPT"
export CUDA_VISIBLE_DEVICES=4,5,6,7
export WANDB_API_KEY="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"

eval "$(conda shell.bash hook)"
conda activate qwen2audio-grpo

LOG_FILE="logs/cm_test_grpo_amr_C_stage1.log"
mkdir -p logs eval_results/cm_test/grpo_amr_C_stage1

echo "[$(date '+%H:%M:%S')] Running cm_test inference..."
torchrun \
    --nproc_per_node=4 \
    --master_addr=127.0.0.1 \
    --master_port=29821 \
    grpo_audio.py \
    --config-path configs/cm_test \
    --config-name cm_test_grpo_amr_C_stage1 \
    2>&1 | tee "$LOG_FILE"

# 4. Compute metrics
PRED=$(find ./eval_results/cm_test/grpo_amr_C_stage1 -name "eval_test_epoch_best.json" -type f | sort | tail -1)
if [ -z "$PRED" ]; then
    echo "ERROR: No prediction file found"
    exit 1
fi
echo "[$(date '+%H:%M:%S')] Computing metrics from $PRED"
PRED_DIR=$(dirname "$PRED")
python convert_and_eval_grpo.py \
    --pred "$PRED" \
    --gt "$GT_FILE" \
    --output-dir "$PRED_DIR" \
    2>&1 | tee logs/cm_test_grpo_amr_C_stage1_metrics.log

echo "[$(date '+%H:%M:%S')] === DONE ==="
echo "Results: $PRED_DIR/eval_results.json"
cat "$PRED_DIR/eval_results.json" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('metrics', {}))"
