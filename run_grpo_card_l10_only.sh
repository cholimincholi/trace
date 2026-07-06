#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_CUDNN_SDPA_ENABLED=0
echo "# GRPO card l10 (lambda=1.0) start $(date +%T)"
torchrun --nproc_per_node=4 --master_port=29516 \
    grpo_audio.py --config-name grpo_fair_card_l10 > logs/grpo_card_l10.log 2>&1
echo ">>> done l10 $(date +%T)"
