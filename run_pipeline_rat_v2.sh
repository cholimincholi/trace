#!/bin/bash
# Pipeline: SFT (rat v2) → merge → GRPO #1 (boundary) → eval → GRPO #2 (lex) → eval
# All on GPU 0,1,2,3 sequentially.

cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=/home1/irteam/Qwen2Audio-GRPO/logs
mkdir -p $LOG

note() { echo "[PIPE $(date '+%H:%M:%S')] $1"; }

# ───── 1) SFT with rationale data ─────
note "Step 1/6: SFT (sft_paper_final_rat_v2) — ~1.5h"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29510 \
  train.py --config-path configs --config-name sft_paper_final_rat \
  > $LOG/pipe_sft_rat_v2.log 2>&1
note "Step 1 done."

# ───── 2) Merge LoRA ─────
note "Step 2/6: Merge LoRA → Qwen2-Audio_sft_paper_final_rat_v2"
SFT_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/sft_paper_final_rat_v2/*/checkpoint_0.pth | head -1)
note "SFT ckpt: $SFT_CKPT"
env CUDA_VISIBLE_DEVICES=0 python merge_lora.py \
  --sft-ckpt "$SFT_CKPT" \
  --output /home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat_v2 \
  --save-hf \
  > $LOG/pipe_merge_rat_v2.log 2>&1
note "Step 2 done."

# ───── 3) GRPO #1 — boundary-only reward ─────
note "Step 3/6: GRPO #1 (boundary reward, rationale base) — ~3h"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29511 \
  grpo_audio.py --config-path configs --config-name grpo_paper_final_rat_boundary \
  > $LOG/pipe_grpo_boundary.log 2>&1
note "Step 3 done."

# ───── 4) Eval GRPO #1 ─────
note "Step 4/6: Eval GRPO #1 (boundary)"
GRPO1_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_rat_boundary/*/checkpoint_0.pth | head -1)
note "GRPO #1 ckpt: $GRPO1_CKPT"
NEW_BASE=/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat_v2
EVAL_DIR1=/home1/irteam/Qwen2Audio-GRPO/Eval/grpo_paper_final_rat_boundary
mkdir -p $EVAL_DIR1

# CM 4 shards parallel
for i in 0 1 2 3; do
  env CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path $NEW_BASE --ckpt $GRPO1_CKPT \
    --output $EVAL_DIR1/cm_test_shard$i.json --explicit_task \
    > $EVAL_DIR1/cm_test_shard$i.log 2>&1 &
done; wait

# UnAV / TUT / TREA / MMAU parallel
env CUDA_VISIBLE_DEVICES=0 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path $NEW_BASE --ckpt $GRPO1_CKPT \
  --output $EVAL_DIR1/unav.json --explicit_task > $EVAL_DIR1/unav.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/TUT_SoundEvents_2017/tut2017_test_eval.json \
  --model_path $NEW_BASE --ckpt $GRPO1_CKPT \
  --output $EVAL_DIR1/tut.json --explicit_task > $EVAL_DIR1/tut.log 2>&1 &
env CUDA_VISIBLE_DEVICES=2 python eval_trea.py \
  --model_path $NEW_BASE --ckpt $GRPO1_CKPT \
  --output $EVAL_DIR1/trea --explicit_task > $EVAL_DIR1/trea.log 2>&1 &
env CUDA_VISIBLE_DEVICES=3 python eval_mmau_r1aqa.py \
  --checkpoint $GRPO1_CKPT \
  --output $EVAL_DIR1/mmau > $EVAL_DIR1/mmau.log 2>&1 &
wait

# R-val
env CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py \
  --model_path $NEW_BASE --ckpt $GRPO1_CKPT \
  --output $EVAL_DIR1/reasoning_val.json > $EVAL_DIR1/reasoning_val.log 2>&1
note "Step 4 done. Results in $EVAL_DIR1"

# ───── 5) GRPO #2 — lex-aware reward ─────
note "Step 5/6: GRPO #2 (lex reward, rationale base) — ~3h"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29512 \
  grpo_audio.py --config-path configs --config-name grpo_paper_final_rat_lex \
  > $LOG/pipe_grpo_lex.log 2>&1
note "Step 5 done."

# ───── 6) Eval GRPO #2 ─────
note "Step 6/6: Eval GRPO #2 (lex)"
GRPO2_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_rat_lex/*/checkpoint_0.pth | head -1)
EVAL_DIR2=/home1/irteam/Qwen2Audio-GRPO/Eval/grpo_paper_final_rat_lex
mkdir -p $EVAL_DIR2

for i in 0 1 2 3; do
  env CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path $NEW_BASE --ckpt $GRPO2_CKPT \
    --output $EVAL_DIR2/cm_test_shard$i.json --explicit_task \
    > $EVAL_DIR2/cm_test_shard$i.log 2>&1 &
done; wait

env CUDA_VISIBLE_DEVICES=0 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path $NEW_BASE --ckpt $GRPO2_CKPT \
  --output $EVAL_DIR2/unav.json --explicit_task > $EVAL_DIR2/unav.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/TUT_SoundEvents_2017/tut2017_test_eval.json \
  --model_path $NEW_BASE --ckpt $GRPO2_CKPT \
  --output $EVAL_DIR2/tut.json --explicit_task > $EVAL_DIR2/tut.log 2>&1 &
env CUDA_VISIBLE_DEVICES=2 python eval_trea.py \
  --model_path $NEW_BASE --ckpt $GRPO2_CKPT \
  --output $EVAL_DIR2/trea --explicit_task > $EVAL_DIR2/trea.log 2>&1 &
env CUDA_VISIBLE_DEVICES=3 python eval_mmau_r1aqa.py \
  --checkpoint $GRPO2_CKPT \
  --output $EVAL_DIR2/mmau > $EVAL_DIR2/mmau.log 2>&1 &
wait

env CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py \
  --model_path $NEW_BASE --ckpt $GRPO2_CKPT \
  --output $EVAL_DIR2/reasoning_val.json > $EVAL_DIR2/reasoning_val.log 2>&1
note "Step 6 done. Results in $EVAL_DIR2"

note "==================================================="
note "PIPELINE COMPLETE"
note "  GRPO #1 (boundary) eval: $EVAL_DIR1"
note "  GRPO #2 (lex)      eval: $EVAL_DIR2"
note "==================================================="
