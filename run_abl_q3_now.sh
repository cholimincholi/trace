#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "===== [Q3] TAG+TAR GRPO on GPU0-3 $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29570 \
  grpo_audio.py --config-path configs --config-name grpo_fair_joint
echo "===== [Q3] DONE $(date +%T) ====="
