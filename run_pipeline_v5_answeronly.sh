#!/bin/bash
# v5 ANSWER-ONLY pipeline: SFT (answer-segment-only timeline) → merge → eval CASTELLA
#   → GRPO (answerseg reward) → eval CASTELLA. All on GPU 4,5,6,7.
# Identical to run_pipeline_v5.sh EXCEPT: reasoning think = answer-segment-only,
# and GRPO uses reasoning_gated_lex_answerseg reward (consistent with answer-only output).
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=/home1/irteam/Qwen2Audio-GRPO/logs
MERGED=/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat_v5_answeronly
note() { echo "[PIPE-V5AO $(date '+%m-%d %H:%M:%S')] $1"; }

eval_castella() {
  local MP="$1" CK="$2" OUT="$3" MODE="$4"
  mkdir -p "$OUT"
  local CKARG SLIDE
  if [ "$CK" = "none" ]; then CKARG="--no_lora"; else CKARG="--ckpt $CK"; fi
  if [ "$MODE" = "sliding" ]; then SLIDE="--sliding --seg_len 60"; else SLIDE=""; fi
  for i in 0 1 2 3; do
    g=$((i+4))
    CUDA_VISIBLE_DEVICES=$g python eval_castella.py \
      --model_path "$MP" $CKARG --output "$OUT/shard$i.json" \
      --shard $i --num_shards 4 --batch_size 4 $SLIDE \
      > "$OUT/shard$i.log" 2>&1 &
  done
  wait
  python eval_castella.py --merge --merge_inputs "$OUT"/shard0.json "$OUT"/shard1.json "$OUT"/shard2.json "$OUT"/shard3.json \
    --merge_output "$OUT/metrics.json" > "$OUT/merge.log" 2>&1
  note "  eval done → $OUT/metrics.json"
  grep -E "mIoU|R@0.5|recall_micro@0.5" "$OUT/merge.log" 2>/dev/null | head -8
}

# ───── 1) SFT (answer-only) ─────
note "Step 1/5: SFT answer-only (~2h)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29532 \
  train.py --config-path configs --config-name sft_paper_final_rat_v5_answeronly \
  > $LOG/pipe_v5ao_sft.log 2>&1
SFT_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/sft_paper_final_rat_v5_answeronly/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$SFT_CKPT" ]; then note "ERROR: no SFT ckpt, abort"; exit 1; fi
note "SFT done. ckpt=$SFT_CKPT"

# ───── 2) Merge LoRA ─────
note "Step 2/5: merge_lora → $MERGED"
env CUDA_VISIBLE_DEVICES=4 python merge_lora.py \
  --sft-ckpt "$SFT_CKPT" --output "$MERGED" --save-hf > $LOG/pipe_v5ao_merge.log 2>&1
if [ ! -f "$MERGED/config.json" ]; then note "ERROR: merge failed, abort"; exit 1; fi
note "merge done."

# ───── 3) Eval CASTELLA (SFT-only) ─────
note "Step 3/5: eval CASTELLA — SFT-only"
eval_castella "$MERGED" none /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5ao_sft          full
eval_castella "$MERGED" none /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5ao_sft_sliding60 sliding

# ───── 4) GRPO (answerseg reward) ─────
note "Step 4/5: GRPO answerseg v5 (~1.5h)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29533 \
  grpo_audio.py --config-path configs --config-name grpo_paper_final_rat_v5_answeronly \
  > $LOG/pipe_v5ao_grpo.log 2>&1
GRPO_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_rat_v5_answeronly/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$GRPO_CKPT" ]; then note "ERROR: no GRPO ckpt"; exit 1; fi
note "GRPO done. ckpt=$GRPO_CKPT"

# ───── 5) Eval CASTELLA (GRPO) ─────
note "Step 5/5: eval CASTELLA — GRPO answerseg"
eval_castella "$MERGED" "$GRPO_CKPT" /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5ao_grpo          full
eval_castella "$MERGED" "$GRPO_CKPT" /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5ao_grpo_sliding60 sliding

note "==================== PIPELINE V5-ANSWERONLY COMPLETE ===================="
