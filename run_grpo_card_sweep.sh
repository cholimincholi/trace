#!/bin/bash
# GRPO cardinality-penalty sweep: lambda = 0.3, 0.5, 1.0 (sequential, GPU 0-3).
# Base = SFT merged (Qwen2-Audio_sft_sweep_tag10_tar10), data = grpo_fair_5k.json,
# everything identical to canonical grpo_fair_tag10_tar10 except reward.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_CUDNN_SDPA_ENABLED=0
mkdir -p logs

for TAG in l03 l05 l10; do
  echo "########################################"
  echo "# GRPO card sweep: $TAG  $(date +%F\ %T)"
  echo "########################################"
  torchrun --nproc_per_node=4 --master_port=29515 \
      grpo_audio.py --config-name grpo_fair_card_${TAG} \
      > logs/grpo_card_${TAG}.log 2>&1
  echo ">>> done $TAG $(date +%T)"
done
echo "===== GRPO CARD SWEEP ALL DONE $(date +%T) ====="
