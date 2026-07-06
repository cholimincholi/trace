#!/bin/bash
# GRA ablation — TAG-only SFT (28.5k grounding, raw Qwen2-Audio base) → eval.
# Counterpart of run_tar_only_pipeline.sh. Identical recipe (ckpt=null raw base,
# by_task, max_epoch 1, LoRA r32/a64), data = ablation_schedule/tag_only_28k.json.
# All on GPU 4,5,6,7. Eval = cm_test / unav100 / trea ONLY (no TUT/MMAU).
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

BASE="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SFT_DIR=Tuned/sft_ablation_tag_only
OUT=Eval/sft_ablation_tag_only
LOG=logs/tag_only_pipeline.log
mkdir -p logs "$OUT"
note() { echo "[TAG-ONLY $(date '+%m-%d %H:%M:%S')] $1" | tee -a "$LOG"; }

# ───── 1) SFT (raw base, TAG-only data) ─────
note "Step 1/2: SFT tag-only (GPU 4,5,6,7)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29542 \
  train.py --config-path configs --config-name sft_ablation_tag_only \
  >> "$LOG" 2>&1
CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then note "ERROR: no SFT ckpt, abort"; exit 1; fi
note "SFT done. ckpt=$CKPT"

# ───── 2) Eval (cm_test / unav100 / trea only; LoRA on raw base) ─────
note "Step 2/2: eval cm/unav/trea → $OUT"
# Phase 1: CM 4 shards parallel on GPU 4,5,6,7
for i in 0 1 2 3; do
  g=$((i+4))
  CUDA_VISIBLE_DEVICES=$g python eval_amr.py \
    --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" \
    --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_test_shard$i.log 2>&1 &
done
wait
# Phase 2: UnAV (GPU 4) + TREA (GPU 5) parallel
CUDA_VISIBLE_DEVICES=4 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_trea.py \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
wait
note "ALL DONE."
note "TREA: $(cat $OUT/trea/summary.json 2>/dev/null)"
grep -iE "mIoU|R@0.5" $OUT/unav.log 2>/dev/null | tail -2 | sed 's/^/[TAG-ONLY] UnAV /'
