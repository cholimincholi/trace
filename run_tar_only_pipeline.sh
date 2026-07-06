#!/bin/bash
# GRA ablation — TAR-only SFT (10k Reasoning, raw Qwen2-Audio base) → eval suite.
# Mirrors the rat_v4 SFT recipe (_scripts/v4_chain.sh) but: ckpt=null (raw base),
# data = ablation_schedule/tar_only_10k_v3.json (TAG supervision removed).
# All on GPU 0,1,2,3 (current session).
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

BASE="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SFT_DIR=Tuned/sft_ablation_tar_only
OUT=Eval/sft_ablation_tar_only
LOG=logs/tar_only_pipeline.log
mkdir -p logs "$OUT"
note() { echo "[TAR-ONLY $(date '+%m-%d %H:%M:%S')] $1" | tee -a "$LOG"; }

# ───── 1) SFT (raw base, TAR-only data) ─────
note "Step 1/2: SFT tar-only (GPU 0,1,2,3)"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29541 \
  train.py --config-path configs --config-name sft_ablation_tar_only \
  >> "$LOG" 2>&1
CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then note "ERROR: no SFT ckpt, abort"; exit 1; fi
note "SFT done. ckpt=$CKPT"

# ───── 2) Eval suite (LoRA on raw base, --explicit_task) ─────
note "Step 2/2: eval suite → $OUT"
# Phase 1: CM 4 shards parallel
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" \
    --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_test_shard$i.log 2>&1 &
done
wait
# Phase 2: UnAV / TUT / TREA / MMAU parallel
CUDA_VISIBLE_DEVICES=0 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_trea.py \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_full.py \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/mmau_full --explicit_task > $OUT/mmau_full.log 2>&1 &
wait
note "ALL DONE. TREA summary:"
cat $OUT/trea/summary.json 2>/dev/null | tee -a "$LOG"
