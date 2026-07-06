#!/bin/bash
# eval_one.sh BASE CKPT EVALDIR g0 g1 g2 g3
# Runs CM(4-shard)/UnAV/TUT/TREA/MMAU-TER/TSQA on the 4 given GPUs.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
BASE=$1; CKPT=$2; O=$3; G=("$4" "$5" "$6" "$7")
mkdir -p "$O"
echo "[eval] base=$BASE ckpt=$CKPT out=$O gpus=${G[*]} $(date +%T)"

# CM 4 shards
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$BASE" --ckpt "$CKPT" --output "$O/cm_test_shard$i.json" --explicit_task \
    > "$O/cm$i.log" 2>&1 &
done; wait

# UnAV / TUT / TREA / MMAU-TER in parallel
CUDA_VISIBLE_DEVICES=${G[0]} python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=${G[1]} python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/tut.json" --explicit_task > "$O/tut.log" 2>&1 &
CUDA_VISIBLE_DEVICES=${G[2]} python eval_trea.py --model_path "$BASE" --ckpt "$CKPT" \
  --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=${G[3]} python eval_mmau_temporal.py --model_path "$BASE" --ckpt "$CKPT" \
  --output "$O/mmau_ter" --explicit_task > "$O/mmau_ter.log" 2>&1 &
wait

# TSQA (deterministic batch1 + explicit_task = 보고 표준)
CUDA_VISIBLE_DEVICES=${G[0]} python eval_tsqa.py --model_path "$BASE" --ckpt "$CKPT" \
  --explicit_task --batch_size 1 --output "$O/tsqa" > "$O/tsqa.log" 2>&1

echo "[eval] DONE $O $(date +%T)"
echo "  CM   $(grep -h mIoU $O/cm0.log | tail -1)"
echo "  UnAV $(grep -h mIoU $O/unav.log | tail -1)"
echo "  TREA $(grep -h Overall $O/trea.log | tail -1)"
echo "  MMAU $(grep -h 'MMAU Temporal Acc' $O/mmau_ter.log | tail -1)"
echo "  TSQA $(python3 -c "import json;s=json.load(open('$O/tsqa/tsqa_summary.json'));print('ov',round(s['overall_acc']*100,2),'no_match',s.get('no_match'))" 2>/dev/null)"
