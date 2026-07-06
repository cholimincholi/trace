#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=logs/v4_sft_eval.log
CKPT=$(ls -td Tuned/sft_paper_final_rat_v4/*/checkpoint_0.pth | head -1)
BASE="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
OUT=Eval/sft_paper_final_rat_v4

mkdir -p $OUT
echo "[$(date +%H:%M:%S)] V4 SFT eval start, CKPT=$CKPT" | tee -a $LOG

# Phase 1: CM 4 shards parallel (GPU 0-3)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path $BASE --ckpt "$CKPT" \
    --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_test_shard$i.log 2>&1 &
done
wait
echo "[$(date +%H:%M:%S)] CM done" | tee -a $LOG

# Phase 2: UnAV/TUT/TREA/MMAU parallel
CUDA_VISIBLE_DEVICES=0 python eval_amr.py \
  --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path $BASE --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_amr.py \
  --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path $BASE --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_trea.py \
  --model_path $BASE --ckpt "$CKPT" --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_full.py \
  --model_path $BASE --ckpt "$CKPT" --output $OUT/mmau_full --explicit_task > $OUT/mmau_full.log 2>&1 &
wait
echo "[$(date +%H:%M:%S)] UnAV/TUT/TREA/MMAU done" | tee -a $LOG

# Phase 3: R-val
CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py \
  --model_path $BASE --ckpt "$CKPT" --output $OUT/reasoning_val.json > $OUT/reasoning_val.log 2>&1
echo "[$(date +%H:%M:%S)] R-val done. V4 SFT EVAL ALL DONE" | tee -a $LOG
