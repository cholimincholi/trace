#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_CUDNN_SDPA_ENABLED=0
echo "# SFT ssdist start $(date +%F\ %T)"
torchrun --nproc_per_node=4 --master_port=29522 \
    train.py --config-name sft_ssdist_tag10_tar10 > logs/sft_ssdist.log 2>&1
echo ">>> done sft_ssdist $(date +%T)"
