#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

echo "=== SCALE SFT START $(date +%T) ==="
# 20:20 (40k) on GPU 0,1,2,3
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29551 \
  train.py --config-path configs --config-name sft_scale_tag20_tar20 \
  > logs/sft_scale_tag20_tar20.log 2>&1 &
P20=$!
# 30:30 (60k) on GPU 4,5,6,7
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29552 \
  train.py --config-path configs --config-name sft_scale_tag30_tar30 \
  > logs/sft_scale_tag30_tar30.log 2>&1 &
P30=$!
echo "20:20 pid $P20 (gpu0-3) | 30:30 pid $P30 (gpu4-7)"
wait $P20; echo "=== 20:20 SFT done $(date +%T) ==="
wait $P30; echo "=== 30:30 SFT done $(date +%T) ==="
echo "=== SCALE SFT ALL DONE $(date +%T) ==="
