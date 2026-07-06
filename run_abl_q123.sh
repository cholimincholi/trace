#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
GPUS=4,5,6,7

echo "[wait] Q4/Q5 종료 대기 $(date +%T)"
while ! grep -qa "Q4+Q5 TRAIN DONE" nohup_abl_q45.out; do sleep 60; done
echo "[go] Q1/Q2/Q3 시작 $(date +%T)"

echo "===== [Q1-A] Sequential SFT: TAG-only (raw base) $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29562 \
  train.py --config-path configs --config-name sft_fair_seqA_tag
SEQA_CK=$(ls -t Tuned/sft_fair_seqA_tag/*/checkpoint_0.pth | head -1)
echo "[Q1-A] done ckpt=$SEQA_CK $(date +%T)"

echo "===== [Q1-B] Sequential SFT: TAR-only (from seqA) $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29563 \
  train.py --config-path configs --config-name sft_fair_seqB_tar ++model.ckpt="$SEQA_CK"
echo "[Q1-B] done $(date +%T)"

echo "===== [Q2] Continued SFT 5k (from joint GRA ckpt) $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29564 \
  train.py --config-path configs --config-name sft_fair_continued5k
echo "[Q2] done $(date +%T)"

echo "===== [Q3] TAG+TAR GRPO (5k+5k, tiou+lex) $(date +%T) ====="
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29565 \
  grpo_audio.py --config-path configs --config-name grpo_fair_joint
echo "[Q3] done $(date +%T)"
echo "===== Q1/Q2/Q3 TRAIN DONE $(date +%T) ====="
