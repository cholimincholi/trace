#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "[wait] Q5 종료 대기 $(date +%T)"
while ! grep -qa "Q4+Q5 TRAIN DONE" nohup_abl_q45.out; do sleep 30; done
echo "[go] Q1/Q2 SFT on 4-7 $(date +%T)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29571 \
  train.py --config-path configs --config-name sft_fair_seqA_tag
SEQA_CK=$(ls -t Tuned/sft_fair_seqA_tag/*/checkpoint_0.pth | head -1)
echo "[Q1-A] done $SEQA_CK $(date +%T)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29572 \
  train.py --config-path configs --config-name sft_fair_seqB_tar ++model.ckpt="$SEQA_CK"
echo "[Q1-B] done $(date +%T)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29573 \
  train.py --config-path configs --config-name sft_fair_continued5k
echo "===== [Q1/Q2] DONE $(date +%T) ====="
