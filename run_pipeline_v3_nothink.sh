#!/bin/bash
# v3 NO-THINK pipeline: SFT (nothink) → merge_lora → GRPO (answer-only reward).
#   TAR/reasoning outputs only <answer>...</answer> (no <think>). grounding unchanged.
#   All on GPU 4,5,6,7.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=/home1/irteam/Qwen2Audio-GRPO/logs
mkdir -p "$LOG"
MERGED=/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_overlap_rephrase_40k_v3_nothink
note() { echo "[PIPE-V3-NOTHINK $(date '+%m-%d %H:%M:%S')] $1"; }

# ───── 1) SFT (no-think) ─────
note "Step 1/3: SFT no-think (GPU 4,5,6,7)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29542 \
  train.py --config-path configs --config-name sft_overlap_rephrase_40k_v3_nothink \
  > $LOG/pipe_v3_nothink_sft.log 2>&1
SFT_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/sft_overlap_rephrase_40k_v3_nothink/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$SFT_CKPT" ]; then note "ERROR: no SFT ckpt found, abort"; exit 1; fi
note "SFT done. ckpt=$SFT_CKPT"

# ───── 2) Merge LoRA ─────
note "Step 2/3: merge_lora → $MERGED"
env CUDA_VISIBLE_DEVICES=4 python merge_lora.py \
  --sft-ckpt "$SFT_CKPT" --output "$MERGED" --save-hf \
  > $LOG/pipe_v3_nothink_merge.log 2>&1
if [ ! -f "$MERGED/config.json" ]; then note "ERROR: merge failed, abort"; exit 1; fi
note "merge done."

# ───── 3) GRPO (answer-only reward) ─────
note "Step 3/3: GRPO no-think answer-only (GPU 4,5,6,7)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29543 \
  grpo_audio.py --config-path configs --config-name grpo_overlap_rephrase_v3_nothink \
  > $LOG/pipe_v3_nothink_grpo.log 2>&1
GRPO_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_overlap_rephrase_v3_nothink/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$GRPO_CKPT" ]; then note "ERROR: no GRPO ckpt"; exit 1; fi
note "GRPO done. ckpt=$GRPO_CKPT"

note "==================== PIPELINE V3 NOTHINK COMPLETE ===================="
note "SFT merged: $MERGED"
note "GRPO ckpt:  $GRPO_CKPT"
