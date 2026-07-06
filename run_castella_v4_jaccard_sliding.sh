#!/bin/bash
# CASTELLA sliding-window (60s) eval of v4 jaccard — 4 shards on GPU 4,5,6,7, then merge.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

BASE="Tuned/Qwen2-Audio_sft_paper_final_rat_v4"
CKPT="Tuned/grpo_paper_final_rat_v4_jaccard/202605242132/checkpoint_0.pth"
OUT="Eval/castella_v4_jaccard_sliding60"
mkdir -p "$OUT" logs

GPUS=(4 5 6 7)
echo "[$(date +%T)] launching 4 sliding shards (seg_len=60) on GPU ${GPUS[*]}"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python eval_castella.py \
    --model_path "$BASE" --ckpt "$CKPT" \
    --output "$OUT/shard$i.json" \
    --sliding --seg_len 60 \
    --shard $i --num_shards 4 --batch_size 4 \
    > "logs/castella_v4_jaccard_sliding_shard$i.log" 2>&1 &
done
wait
echo "[$(date +%T)] all shards done, merging..."

python eval_castella.py --merge \
  --merge_inputs "$OUT"/shard0.json "$OUT"/shard1.json "$OUT"/shard2.json "$OUT"/shard3.json \
  --merge_output "$OUT/metrics.json" \
  > "logs/castella_v4_jaccard_sliding_merge.log" 2>&1

echo "[$(date +%T)] DONE. metrics:"
cat "logs/castella_v4_jaccard_sliding_merge.log"
