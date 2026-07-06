#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "=== SFT v3cot START $(date +%T) ==="
env CUDA_VISIBLE_DEVICES=0,1,6,7 torchrun --nproc_per_node=4 --master_port=29571 \
  train.py --config-path configs --config-name sft_v3cot_tag10_tar10
echo "=== SFT v3cot DONE $(date +%T) ==="
