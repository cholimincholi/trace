#!/bin/bash
# v3 NO-THINK GRPO RE-RUN (bug fix: GRPO Q think-instr stripped → grpo_overlap_v3_5k_nothink.json).
#   SFT + merge already done; this runs GRPO only, then eval. GPU 4,5,6,7.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=/home1/irteam/Qwen2Audio-GRPO/logs
note() { echo "[GRPO-V3-NOTHINK-RERUN $(date '+%m-%d %H:%M:%S')] $1"; }

# ───── GRPO (answer-only reward, no-think) ─────
note "GRPO no-think answer-only (GPU 4,5,6,7), data=grpo_overlap_v3_5k_nothink.json"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29543 \
  grpo_audio.py --config-path configs --config-name grpo_overlap_rephrase_v3_nothink \
  > $LOG/grpo_v3_nothink_rerun.log 2>&1
GRPO_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_overlap_rephrase_v3_nothink/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$GRPO_CKPT" ]; then note "ERROR: no GRPO ckpt, abort"; exit 1; fi
note "GRPO done. ckpt=$GRPO_CKPT"

# ───── Eval (no_think) — reuse existing GRPO eval script (merged base + GRPO LoRA) ─────
note "Eval GRPO no-think → Eval/grpo_overlap_rephrase_v3_nothink"
bash run_grpo_v3_nothink_eval.sh > $LOG/grpo_v3_nothink_rerun_eval.log 2>&1
note "==================== GRPO V3 NOTHINK RERUN COMPLETE ===================="
note "GRPO ckpt: $GRPO_CKPT"
