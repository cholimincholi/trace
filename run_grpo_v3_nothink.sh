#!/bin/bash
# no-think GRPO: answer-only reward on merged no-think SFT. GPU 4,5,6,7.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29544 \
  grpo_audio.py --config-path configs --config-name grpo_overlap_rephrase_v3_nothink
