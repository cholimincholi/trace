#!/bin/bash
# Per-(ckpt,dataset) eval. Args: <name> <ds> <model_path> <ckpt_or_NULL> <gpu>
set -e
NAME="$1"
DS="$2"          # unav or tut
MODEL_PATH="$3"
CKPT="$4"
GPU="$5"

ROOT=/home1/irteam/Qwen2Audio-GRPO
OUT=$ROOT/eval_results/amr_extra/${NAME}__${DS}
mkdir -p "$OUT"

if [ "$DS" = "unav" ]; then
    VAL=$ROOT/_DATASETS/unav100-subset/unav100-subset_reformatted.json
elif [ "$DS" = "tut" ]; then
    VAL=$ROOT/_DATASETS/tutse2017/tut2017_eval.json
else
    echo "unknown DS $DS"; exit 1
fi

if [ "$CKPT" = "NULL" ]; then
    CKPT_FLAG="--no_lora"
else
    CKPT_FLAG="--ckpt $CKPT"
fi

echo "[$(date +%H:%M:%S)] [$NAME/$DS] GPU=$GPU"
CUDA_VISIBLE_DEVICES=$GPU conda run -n qwen2audio-grpo python $ROOT/eval_amr.py \
    $CKPT_FLAG --model_path "$MODEL_PATH" \
    --val_ann $VAL --output $OUT/result.json \
    --batch_size 16 --explicit_task \
    > $OUT/run.log 2>&1
echo "[$(date +%H:%M:%S)] [$NAME/$DS] DONE"
