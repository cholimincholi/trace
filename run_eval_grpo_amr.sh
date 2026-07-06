#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO

echo "[$(date)] Starting GRPO AMR eval..."

# B: all-mixed GRPO
echo "[$(date)] Evaluating grpo_amr_B..."
CUDA_VISIBLE_DEVICES=4,5,6,7 conda run -n qwen2audio-grpo python eval_amr.py \
    --ckpt Tuned/grpo_amr_B/202605081359/checkpoint_0.pth \
    --val_ann _DATASETS/Clotho-Moment/cm_test_eval.json \
    --output eval_results/amr/grpo_amr_B_cm.json \
    --num_gpus 4 --batch_size 32 --think

# C stage1 (May 7 run)
echo "[$(date)] Evaluating grpo_amr_C_stage1 (May7)..."
CUDA_VISIBLE_DEVICES=4,5,6,7 conda run -n qwen2audio-grpo python eval_amr.py \
    --ckpt Tuned/grpo_amr_C_stage1/202605072353/checkpoint_0.pth \
    --val_ann _DATASETS/Clotho-Moment/cm_test_eval.json \
    --output eval_results/amr/grpo_amr_C_stage1_may7_cm.json \
    --num_gpus 4 --batch_size 32 --think

echo "[$(date)] All eval done."
