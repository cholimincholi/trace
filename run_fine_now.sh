#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
echo "[fine] SFT on GPU4-7 $(date +%T)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29581 \
  train.py --config-path configs --config-name sft_fine_count
CK=$(ls -t Tuned/sft_fine_count/*/checkpoint_0.pth | head -1)
echo "[fine] SFT done $CK $(date +%T)"
mkdir -p Eval/fine_count
echo "[fine] eval TREA + TSQA $(date +%T)"
CUDA_VISIBLE_DEVICES=4 python eval_trea.py --model_path "$RAW" --ckpt "$CK" --explicit_task \
  --output Eval/fine_count/trea > Eval/fine_count/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_tsqa.py --model_path "$RAW" --ckpt "$CK" --explicit_task --batch_size 1 \
  --output Eval/fine_count/tsqa > Eval/fine_count/tsqa.log 2>&1 &
wait
echo "===== FINE-COUNT DONE $(date +%T) ====="
EOF
