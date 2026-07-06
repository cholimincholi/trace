#!/bin/bash
# Parallel completion: FULL shards already running on GPU 0-3 (just merge them);
# launch SLIDING(60s) on GPU 4-7 concurrently. Then merge both, print results.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

BASE="Tuned/Qwen2-Audio_sft_sweep_tag10_tar10"
CKPT="Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth"
FOUT="Eval/castella_fair_tag10_tar10"
SOUT="Eval/castella_fair_tag10_tar10_sliding60"
SG=(4 5 6 7)
mkdir -p "$SOUT" logs

# 1. launch SLIDING on GPU 4,5,6,7
echo "[$(date +%T)] launching 4 SLIDING shards (seg_len=60) on GPU ${SG[*]}"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${SG[$i]} python eval_castella.py \
    --model_path "$BASE" --ckpt "$CKPT" \
    --output "$SOUT/shard$i.json" --sliding --seg_len 60 \
    --shard $i --num_shards 4 --batch_size 4 \
    > "logs/castella_fair_sliding60_shard$i.log" 2>&1 &
done

# 2. meanwhile wait for FULL shards (running on 0-3) to finish, then merge
echo "[$(date +%T)] waiting for FULL shards (GPU 0-3) to finish..."
until [ -f "$FOUT/shard0.json" ] && [ -f "$FOUT/shard1.json" ] && \
      [ -f "$FOUT/shard2.json" ] && [ -f "$FOUT/shard3.json" ]; do sleep 20; done
sleep 5
python eval_castella.py --merge \
  --merge_inputs "$FOUT"/shard0.json "$FOUT"/shard1.json "$FOUT"/shard2.json "$FOUT"/shard3.json \
  --merge_output "$FOUT/metrics.json" > "logs/castella_fair_merge.log" 2>&1
echo "[$(date +%T)] FULL merged."

# 3. wait for sliding shards, then merge
wait
sleep 5
python eval_castella.py --merge \
  --merge_inputs "$SOUT"/shard0.json "$SOUT"/shard1.json "$SOUT"/shard2.json "$SOUT"/shard3.json \
  --merge_output "$SOUT/metrics.json" > "logs/castella_fair_sliding60_merge.log" 2>&1
echo "[$(date +%T)] SLIDING merged."

echo "########## FULL (single-pass, GPU 0-3) ##########"
cat "logs/castella_fair_merge.log"
echo; echo "########## SLIDING-WINDOW 60s (GPU 4-7) ##########"
cat "logs/castella_fair_sliding60_merge.log"
echo "[$(date +%T)] ALL DONE"
