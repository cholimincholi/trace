#!/bin/bash
# run_eval.sh
# Qwen2-Audio GRPO evaluation: inference + TVG metrics
#
# Usage:
#   bash run_eval.sh [GPU_ID] [CHECKPOINT_PATH] [TAG]
#
# Example:
#   bash run_eval.sh 0
#   bash run_eval.sh 0 ./Tuned/grpo/202603101824/checkpoint_best.pth
#   bash run_eval.sh 0 ./Tuned/grpo/202603101824/checkpoint_2.pth "grpo_ep2_unav100"

set -e

GPU_ID=${1:-0}
CKPT=${2:-"/mnt/storage/avqa/workspace/AudioMR/Qwen2Audio-GRPO/Tuned/grpo/202603101824/checkpoint_2.pth"}
TAG=${3:-""}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
GT_FILE="/mnt/storage/avqa/workspace/AudioMR/_DATASET/02_Prepare_Data/unav100-subset_reformatted.json"

# Build output dir: grpo_eval_output/YYYYMMDD_HHMMSS[_TAG]
if [ -n "${TAG}" ]; then
    OUTPUT_DIR="./grpo_eval_output/${TIMESTAMP}_${TAG}"
else
    OUTPUT_DIR="./grpo_eval_output/${TIMESTAMP}"
fi
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Qwen2-Audio GRPO AMR Evaluation"
echo " GPU: ${GPU_ID}"
echo " Checkpoint: ${CKPT}"
echo " GT file: ${GT_FILE}"
echo " Tag: ${TAG:-'(none)'}"
echo " Output: ${OUTPUT_DIR}"
echo "============================================"

# Save run config
cat > "${OUTPUT_DIR}/run_config.json" <<RUNCFG
{
    "timestamp": "${TIMESTAMP}",
    "tag": "${TAG}",
    "gpu_id": ${GPU_ID},
    "checkpoint": "${CKPT}",
    "gt_file": "${GT_FILE}",
    "test_config": "configs/test/test_raw.yaml",
    "command": "$0 $*"
}
RUNCFG

echo ""
echo "[Step 1] Running inference..."

CUDA_VISIBLE_DEVICES=${GPU_ID} python grpo_audio.py --config-path configs/test --config-name test_raw \
    model.ckpt="${CKPT}" \
    2>&1 | tee "${OUTPUT_DIR}/eval_inference.log"

# Find the output JSON (most recent eval_test_epoch_best.json)
PRED_FILE=$(find ./eval_results -name "eval_test_epoch_best.json" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | awk '{print $2}')

if [ -z "${PRED_FILE}" ]; then
    echo "ERROR: Could not find eval output JSON. Check ${OUTPUT_DIR}/eval_inference.log"
    exit 1
fi

echo ""
echo "Found prediction file: ${PRED_FILE}"

# Copy pred file into output dir for archival
cp "${PRED_FILE}" "${OUTPUT_DIR}/predictions.json"

# Step 2: Compute TVG metrics
echo ""
echo "[Step 2] Computing TVG metrics..."

python convert_and_eval_grpo.py \
    --pred "${PRED_FILE}" \
    --gt "${GT_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${OUTPUT_DIR}/eval_metrics.log"

echo ""
echo "============================================"
echo " Evaluation complete!"
echo " Results: ${OUTPUT_DIR}/eval_results.json"
echo " Run config: ${OUTPUT_DIR}/run_config.json"
echo "============================================"
