#!/bin/bash
# Auto eval after GRPO training finishes
# Sequence:
#   1) Wait for GRPO training to finish
#   2) Find latest checkpoint
#   3) Run 6 benchmark evals on GPUs 0-3
cd /home1/irteam/Qwen2Audio-GRPO

NEW_BASE="/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat"
EVAL_DIR="/home1/irteam/Qwen2Audio-GRPO/Eval/grpo_paper_final_lex"
LOG_DIR="/home1/irteam/Qwen2Audio-GRPO/logs"

mkdir -p $EVAL_DIR

echo "[Wait] for GRPO training to finish..."
while pgrep -f "grpo_audio.py.*grpo_paper_final_lex" > /dev/null; do
    sleep 60
done
echo "[Done] training finished. Locating checkpoint..."

CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_lex/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then
    echo "[ERROR] no checkpoint found"; exit 1
fi
echo "[Ckpt] $CKPT"

source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

# ───── Phase 1: CM 4 shards parallel on GPU 0-3 ─────
echo "[Phase 1] CM 4 shards (GPU 0-3 parallel)..."
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path $NEW_BASE --ckpt $CKPT \
    --output $EVAL_DIR/cm_test_shard$i.json \
    --explicit_task \
    > $EVAL_DIR/cm_test_shard$i.log 2>&1 &
done; wait
echo "[Phase 1] done."

# ───── Phase 2: UnAV / TUT / TREA / MMAU parallel on GPU 0-3 ─────
echo "[Phase 2] UnAV+TUT+TREA+MMAU (parallel GPU 0-3)..."
CUDA_VISIBLE_DEVICES=0 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path $NEW_BASE --ckpt $CKPT \
  --output $EVAL_DIR/unav.json \
  --explicit_task \
  > $EVAL_DIR/unav.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python eval_amr.py \
  --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/TUT_SoundEvents_2017/tut2017_test_eval.json \
  --model_path $NEW_BASE --ckpt $CKPT \
  --output $EVAL_DIR/tut.json \
  --explicit_task \
  > $EVAL_DIR/tut.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python eval_trea.py \
  --model_path $NEW_BASE --ckpt $CKPT \
  --output $EVAL_DIR/trea \
  --explicit_task \
  > $EVAL_DIR/trea.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python eval_mmau_r1aqa.py \
  --checkpoint $CKPT \
  --output $EVAL_DIR/mmau \
  > $EVAL_DIR/mmau.log 2>&1 &

wait
echo "[Phase 2] done."

# ───── Phase 3: R-val on GPU 0 ─────
echo "[Phase 3] R-val..."
CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py \
  --model_path $NEW_BASE --ckpt $CKPT \
  --output $EVAL_DIR/reasoning_val.json \
  > $EVAL_DIR/reasoning_val.log 2>&1
echo "[Phase 3] done."

echo "==================================================="
echo "[ALL DONE] Eval results in: $EVAL_DIR"
echo "==================================================="
ls $EVAL_DIR/*.json $EVAL_DIR/*.log 2>/dev/null
