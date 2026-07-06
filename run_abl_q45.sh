#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "===== [Q4] answer-only reward GRPO $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29560 \
  grpo_audio.py --config-path configs --config-name grpo_fair_answeronly
echo "[Q4] done $(date +%T)"
echo "===== [Q5] partial-timeline reward GRPO $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29561 \
  grpo_audio.py --config-path configs --config-name grpo_fair_answerseg
echo "[Q5] done $(date +%T)"
echo "===== Q4+Q5 TRAIN DONE $(date +%T) ====="
