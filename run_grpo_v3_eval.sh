#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
BASE=/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_overlap_rephrase_40k_v3
SFT_DIR=Tuned/grpo_overlap_rephrase_v3
OUT=Eval/grpo_overlap_rephrase_v3; LOG=logs/grpo_v3_eval.log
mkdir -p "$OUT"; echo "[$(date +%H:%M:%S)] wait GRPO..." > $LOG
while pgrep -f "grpo_audio.py --config-path configs --config-name grpo_overlap_rephrase_v3" >/dev/null; do sleep 30; done
CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
[ -z "$CKPT" ] && { echo "no ckpt" >> $LOG; exit 1; }
echo "[$(date +%H:%M:%S)] GRPO done ckpt=$CKPT, eval" >> $LOG
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json --model_path "$BASE" --ckpt "$CKPT" --output $OUT/cm_test_shard$i.json --explicit_task > $OUT/cm_shard$i.log 2>&1 & done
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json --model_path "$BASE" --ckpt "$CKPT" --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json --model_path "$BASE" --ckpt "$CKPT" --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$BASE" --ckpt "$CKPT" --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CKPT" --output $OUT/mmau_full --explicit_task > $OUT/mmau_full.log 2>&1 &
wait
echo "[$(date +%H:%M:%S)] EVAL DONE" >> $LOG
