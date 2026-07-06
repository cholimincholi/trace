#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
BASE=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CKPT=/home1/irteam/Qwen2Audio-GRPO/Tuned/sft_poly_tag30_tar10/202606140325/checkpoint_0.pth
OUT=/home1/irteam/Qwen2Audio-GRPO/Eval/sft_poly_tag30_tar10
mkdir -p $OUT
# Phase 1: CM 4 shards (GPU 4-7)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_shard$i.log 2>&1 &
done; wait
echo "[phase1] CM done"
# Phase 2: UnAV / TUT / TREA / MMAU-TER(48) on GPU 4-7
CUDA_VISIBLE_DEVICES=4 python eval_amr.py \
  --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py \
  --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_temporal.py \
  --ckpt "$CKPT" --output $OUT/mmau_ter --explicit_task > $OUT/mmau_ter.log 2>&1 &
wait
echo "EVAL DONE"
