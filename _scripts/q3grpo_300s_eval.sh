#!/bin/bash
# Qwen3-Omni 300step GRPO eval — 8 GPU fan-out
set -u
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

CKPT="/home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_qwen3omni_paper_final_rat_v4_joint_300s/202605261414/checkpoint_0.pth"
OUT="/home1/irteam/Qwen2Audio-GRPO/eval_results/qwen3omni_grpo_v4_300step"
LOG_DIR="/home1/irteam/Qwen2Audio-GRPO/logs"
mkdir -p "$OUT" "$LOG_DIR"
MAIN_LOG="$LOG_DIR/q3grpo_300s_eval_main.log"

echo "[$(date +%F\ %T)] q3 300step eval START | ckpt=$CKPT | out=$OUT" | tee -a "$MAIN_LOG"

# CM (6649 samples) — 4-way shard on GPU 0-3
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i nohup python eval_qwen3omni_sft_all.py \
    --ckpt "$CKPT" --output-base "$OUT" --benchmarks cm --shard "$i/4" \
    > "$LOG_DIR/q3grpo_300s_eval_cm_s$i.log" 2>&1 &
done

# TREA (600 samples, all 3 subtasks) — GPU 4
CUDA_VISIBLE_DEVICES=4 nohup python eval_qwen3omni_sft_all.py \
  --ckpt "$CKPT" --output-base "$OUT" --benchmarks trea --shard "0/1" \
  > "$LOG_DIR/q3grpo_300s_eval_trea.log" 2>&1 &

# UnAV (100 samples) — GPU 5
CUDA_VISIBLE_DEVICES=5 nohup python eval_qwen3omni_sft_all.py \
  --ckpt "$CKPT" --output-base "$OUT" --benchmarks unav --shard "0/1" \
  > "$LOG_DIR/q3grpo_300s_eval_unav.log" 2>&1 &

# TUT (104 samples) — GPU 6
CUDA_VISIBLE_DEVICES=6 nohup python eval_qwen3omni_sft_all.py \
  --ckpt "$CKPT" --output-base "$OUT" --benchmarks tut --shard "0/1" \
  > "$LOG_DIR/q3grpo_300s_eval_tut.log" 2>&1 &

# MMAU (990 samples) — GPU 7
CUDA_VISIBLE_DEVICES=7 nohup python eval_qwen3omni_sft_all.py \
  --ckpt "$CKPT" --output-base "$OUT" --benchmarks mmau --shard "0/1" \
  > "$LOG_DIR/q3grpo_300s_eval_mmau.log" 2>&1 &

wait
echo "[$(date +%F\ %T)] q3 300step eval ALL DONE" | tee -a "$MAIN_LOG"
