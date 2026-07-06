#!/bin/bash
# AMR GRPO Training — R1-AQA trainer + Windowed Audio + DeepSpeed Zero3

set -e

CONFIG=${1:-configs/grpo/grpo_amr_15k.yaml}

export CUDA_VISIBLE_DEVICES=4,5,6,7
export WANDB_API_KEY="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"

mkdir -p logs
source activate r1aqa

LOG_FILE="logs/grpo_amr_$(basename ${CONFIG%.yaml}).log"

torchrun \
    --nproc_per_node=4 \
    --master_addr=127.0.0.1 \
    --master_port=29810 \
    grpo_amr/train.py \
    --config "$CONFIG" \
    2>&1 | tee "$LOG_FILE"
