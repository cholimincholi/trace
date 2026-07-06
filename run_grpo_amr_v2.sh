#!/bin/bash
# AMR GRPO Training — grpo_audio.py (DDP, proven codebase)
# Usage: bash run_grpo_amr_v2.sh A        -> Condition A (naive 30k)
#        bash run_grpo_amr_v2.sh B        -> Condition B (model-guided 3k)
#        bash run_grpo_amr_v2.sh C_stage1 -> Condition C stage1 (medium 2k)
#        bash run_grpo_amr_v2.sh C_stage2 -> Condition C stage2 (med+hard 3k)

set -e

COND=${1:-A}
CONFIG_NAME="grpo_amr_${COND}"

export CUDA_VISIBLE_DEVICES=4,5,6,7
export WANDB_API_KEY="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"

mkdir -p logs
source activate qwen2audio-grpo

LOG_FILE="logs/grpo_amr_${COND}.log"

echo "Starting GRPO Condition ${COND} | config: ${CONFIG_NAME}"
echo "Log: ${LOG_FILE}"

torchrun \
    --nproc_per_node=4 \
    --master_addr=127.0.0.1 \
    --master_port=29820 \
    grpo_audio.py \
    --config-name "${CONFIG_NAME}" \
    2>&1 | tee "${LOG_FILE}"
