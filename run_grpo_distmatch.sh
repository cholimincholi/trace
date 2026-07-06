#!/bin/bash
# GRPO on distribution-matched 5k (preserves SFT/val count+duration dist).
# Canonical reward (reasoning_gated_lex), NO card penalty. GPU 0,1,2,3.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_CUDNN_SDPA_ENABLED=0
mkdir -p logs
echo "# GRPO distmatch start $(date +%F\ %T)"
torchrun --nproc_per_node=4 --master_port=29517 \
    grpo_audio.py --config-name grpo_fair_distmatch \
    > logs/grpo_distmatch.log 2>&1
echo ">>> done distmatch $(date +%T)"
