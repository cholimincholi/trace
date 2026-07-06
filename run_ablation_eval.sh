#!/bin/bash
# run_ablation_eval.sh - single-GPU eval of one ckpt for CM + TREA + MMAU + R-val
# Usage: bash run_ablation_eval.sh <name> <model_path> <ckpt_or_NULL> <gpu>

set -e
NAME="$1"
MODEL_PATH="$2"
CKPT="$3"
GPU="$4"

ROOT=/home1/irteam/Qwen2Audio-GRPO
OUT=$ROOT/eval_results/ablation_${NAME}
mkdir -p "$OUT"

# CKPT_FLAG: NULL means SFT-only base (--no_lora)
if [ "$CKPT" = "NULL" ]; then
    CKPT_FLAG_AMR="--no_lora"
    CKPT_FLAG="--no_lora"
else
    CKPT_FLAG_AMR="--ckpt $CKPT"
    CKPT_FLAG="--ckpt $CKPT"
fi

CM_VAL=$ROOT/_DATASETS/Clotho-Moment/cm_test_eval.json

echo "[$(date +%H:%M:%S)] === [$NAME] start, GPU=$GPU ==="

# Each eval is sequential on this GPU
echo "[$(date +%H:%M:%S)] [$NAME] CM"
CUDA_VISIBLE_DEVICES=$GPU conda run -n qwen2audio-grpo python $ROOT/eval_amr.py \
    $CKPT_FLAG_AMR --model_path "$MODEL_PATH" \
    --val_ann $CM_VAL --output $OUT/cm.json \
    --batch_size 16 --explicit_task \
    > $OUT/cm.log 2>&1 || echo "  [$NAME] CM FAILED"

echo "[$(date +%H:%M:%S)] [$NAME] TREA"
CUDA_VISIBLE_DEVICES=$GPU conda run -n qwen2audio-grpo python $ROOT/eval_trea.py \
    $CKPT_FLAG --model_path "$MODEL_PATH" \
    --output $OUT/trea --batch_size 8 --explicit_task \
    > $OUT/trea.log 2>&1 || echo "  [$NAME] TREA FAILED"

echo "[$(date +%H:%M:%S)] [$NAME] MMAU"
CUDA_VISIBLE_DEVICES=$GPU conda run -n qwen2audio-grpo python $ROOT/eval_mmau_full.py \
    $CKPT_FLAG --model_path "$MODEL_PATH" \
    --output $OUT/mmau.json --batch_size 8 --explicit_task \
    > $OUT/mmau.log 2>&1 || echo "  [$NAME] MMAU FAILED"

echo "[$(date +%H:%M:%S)] [$NAME] R-val"
CUDA_VISIBLE_DEVICES=$GPU conda run -n qwen2audio-grpo python $ROOT/eval_reasoning_val.py \
    $CKPT_FLAG --model_path "$MODEL_PATH" \
    --output $OUT/rval.json --batch_size 8 --explicit_task \
    > $OUT/rval.log 2>&1 || echo "  [$NAME] R-val FAILED"

echo "[$(date +%H:%M:%S)] === [$NAME] DONE ==="
