#!/bin/bash
# Eval for SFT-only NO-THINK v3 model. GPU 4,5,6,7 ONLY (0-3 used by others).
# TREA & MMAU get --no_think (reasoning answers w/o <think>). grounding unchanged.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
BASE="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SFT_DIR=Tuned/sft_overlap_rephrase_40k_v3_nothink
OUT=Eval/sft_overlap_rephrase_40k_v3_nothink
LOG=logs/overlap_eval_v3_nothink.log
mkdir -p "$OUT"
note() { echo "[EVAL-NOTHINK $(date '+%m-%d %H:%M:%S')] $1" | tee -a $LOG; }

# 1) wait for SFT to finish, then for driver (merge + aborted GRPO) to fully exit
note "waiting for SFT to finish..."
while pgrep -f "train.py --config-path configs --config-name sft_overlap_rephrase_40k_v3_nothink" >/dev/null; do sleep 30; done
note "SFT process gone. waiting for pipeline driver (merge/grpo) to exit & free GPUs..."
while pgrep -f "run_pipeline_v3_nothink" >/dev/null; do sleep 15; done
while pgrep -f "merge_lora.py" >/dev/null; do sleep 10; done
sleep 5
CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
[ -z "$CKPT" ] && { note "ERROR: no SFT ckpt found"; exit 1; }
note "ckpt=$CKPT — eval start"

# 2) Round 1: Clotho-Moment grounding, 4 shards on GPU 4,5,6,7
note "Round 1/2: CM grounding (4 shards, GPU 4-7)"
for i in 0 1 2 3; do
  g=$((i+4))
  CUDA_VISIBLE_DEVICES=$g python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_shard$i.log 2>&1 &
done
wait
note "Round 1 done."

# 3) Round 2: UnAV(4) / TUT(5) / TREA(6, no_think) / MMAU(7, no_think)
note "Round 2/2: UnAV/TUT/TREA/MMAU (GPU 4-7)"
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$BASE" --ckpt "$CKPT" \
  --output $OUT/trea --explicit_task --no_think > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CKPT" \
  --output $OUT/mmau_full --explicit_task --no_think > $OUT/mmau_full.log 2>&1 &
wait
note "Round 2 done."

# 4) summary
note "==================== EVAL DONE ===================="
echo "=== TREA ===" | tee -a $LOG; cat $OUT/trea/summary.json 2>/dev/null | tee -a $LOG
echo "" | tee -a $LOG
echo "=== MMAU ===" | tee -a $LOG
python -c "import json;s=json.load(open('$OUT/mmau_full/summary.json'));print('overall',s.get('overall',{}).get('acc'),'sound',s.get('sound',{}).get('acc'))" 2>&1 | tee -a $LOG
