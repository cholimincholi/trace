#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
BASE="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SFT_DIR=Tuned/sft_overlap_rephrase_40k_v3
OUT=Eval/sft_overlap_rephrase_40k_v3
LOG=logs/overlap_eval_v3.log
mkdir -p "$OUT"
echo "[$(date '+%H:%M:%S')] waiting SFT..." > $LOG
while pgrep -f "train.py --config-name sft_overlap_rephrase_40k_v3" >/dev/null; do sleep 30; done
CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
[ -z "$CKPT" ] && { echo "no ckpt" >> $LOG; exit 1; }
echo "[$(date '+%H:%M:%S')] SFT done ckpt=$CKPT, eval start" >> $LOG
# CM 4 shards (GPU 0-3)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" --output $OUT/cm_test_shard$i.json --explicit_task \
    > $OUT/cm_shard$i.log 2>&1 &
done
# UnAV/TUT/TREA/MMAU (GPU 4-7)
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$BASE" --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$BASE" --ckpt "$CKPT" \
  --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CKPT" \
  --output $OUT/mmau_full --explicit_task > $OUT/mmau_full.log 2>&1 &
wait
echo "[$(date '+%H:%M:%S')] EVAL DONE" >> $LOG
echo "=== TREA ===" >> $LOG; cat $OUT/trea/summary.json >> $LOG 2>/dev/null
echo "=== MMAU ===" >> $LOG; python -c "import json;s=json.load(open('$OUT/mmau_full/summary.json'));print('overall',s['overall']['acc'],'sound',s['sound']['acc'])" >> $LOG 2>&1
