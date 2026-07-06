#!/bin/bash
# v5 pipeline: wait for running SFT v5 → merge_lora → eval CASTELLA (SFT-only)
#              → GRPO jaccard → eval CASTELLA (GRPO). All on GPU 4,5,6,7.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=/home1/irteam/Qwen2Audio-GRPO/logs
V5_MERGED=/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat_v5
note() { echo "[PIPE-V5 $(date '+%m-%d %H:%M:%S')] $1"; }

# CASTELLA eval helper: shards over GPU 4-7, then merge.
#   $1=model_path  $2=ckpt(or "none")  $3=out_dir  $4=mode(full|sliding)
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
  grep -E "mIoU|R@0.5|recall_micro@0.5|recall_macro@0.5" "$OUT/merge.log" 2>/dev/null | head -8
}

# ───── 1) Wait for running SFT v5 ─────
note "Step 1/5: waiting for SFT v5 to finish..."
while pgrep -f "config-name sft_paper_final_rat_v5" > /dev/null; do sleep 60; done
SFT_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/sft_paper_final_rat_v5/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$SFT_CKPT" ]; then note "ERROR: no SFT ckpt found, abort"; exit 1; fi
note "SFT done. ckpt=$SFT_CKPT"

# ───── 2) Merge LoRA ─────
note "Step 2/5: merge_lora → $V5_MERGED"
env CUDA_VISIBLE_DEVICES=4 python merge_lora.py \
  --sft-ckpt "$SFT_CKPT" --output "$V5_MERGED" --save-hf \
  > $LOG/pipe_v5_merge.log 2>&1
if [ ! -f "$V5_MERGED/config.json" ]; then note "ERROR: merge failed, abort"; exit 1; fi
note "merge done."

# ───── 3) Eval CASTELLA on SFT-only (isolates AMR-data effect) ─────
note "Step 3/5: eval CASTELLA — SFT-only (no GRPO)"
eval_castella "$V5_MERGED" none /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5_sft          full
eval_castella "$V5_MERGED" none /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5_sft_sliding60 sliding

# ───── 4) GRPO jaccard (reasoning TAR-only, same as v4) ─────
note "Step 4/5: GRPO jaccard v5 (~1.5h)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29531 \
  grpo_audio.py --config-path configs --config-name grpo_paper_final_rat_v5_jaccard \
  > $LOG/pipe_v5_grpo.log 2>&1
GRPO_CKPT=$(ls -td /home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_rat_v5_jaccard/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$GRPO_CKPT" ]; then note "ERROR: no GRPO ckpt, skip step5"; exit 1; fi
note "GRPO done. ckpt=$GRPO_CKPT"

# ───── 5) Eval CASTELLA on GRPO ckpt (v4-comparable) ─────
note "Step 5/5: eval CASTELLA — GRPO jaccard v5"
eval_castella "$V5_MERGED" "$GRPO_CKPT" /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5_jaccard          full
eval_castella "$V5_MERGED" "$GRPO_CKPT" /home1/irteam/Qwen2Audio-GRPO/Eval/castella_v5_jaccard_sliding60 sliding

note "==================== PIPELINE V5 COMPLETE ===================="
note "SFT-only:  Eval/castella_v5_sft{,_sliding60}/metrics.json"
note "GRPO jacc: Eval/castella_v5_jaccard{,_sliding60}/metrics.json"
