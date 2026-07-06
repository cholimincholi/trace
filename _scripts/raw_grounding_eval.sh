#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=logs/raw_grounding_eval.log
OUT=Eval/raw_qwen/grounding
mkdir -p $OUT
echo "[$(date +%H:%M:%S)] raw Qwen2-Audio grounding eval start" | tee -a $LOG

# Phase 1: CM 4 shards on GPU 5,6,7 (shard3 reuses GPU5)
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --no_lora \
  --val_ann _DATASETS/Clotho-Moment/cm_test_shard0.json \
  --output $OUT/cm_test_shard0.json --explicit_task --batch_size 48 > $OUT/cm0.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_amr.py --no_lora \
  --val_ann _DATASETS/Clotho-Moment/cm_test_shard1.json \
  --output $OUT/cm_test_shard1.json --explicit_task --batch_size 48 > $OUT/cm1.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_amr.py --no_lora \
  --val_ann _DATASETS/Clotho-Moment/cm_test_shard2.json \
  --output $OUT/cm_test_shard2.json --explicit_task --batch_size 48 > $OUT/cm2.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --no_lora \
  --val_ann _DATASETS/Clotho-Moment/cm_test_shard3.json \
  --output $OUT/cm_test_shard3.json --explicit_task --batch_size 48 > $OUT/cm3.log 2>&1 &
# UnAV + TUT parallel on 6,7
CUDA_VISIBLE_DEVICES=6 python eval_amr.py --no_lora \
  --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --output $OUT/unav.json --explicit_task --batch_size 48 > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_amr.py --no_lora \
  --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --output $OUT/tut.json --explicit_task --batch_size 48 > $OUT/tut.log 2>&1 &
wait
echo "[$(date +%H:%M:%S)] raw grounding eval ALL DONE" | tee -a $LOG
