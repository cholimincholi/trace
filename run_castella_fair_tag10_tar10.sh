#!/bin/bash
# CASTELLA length-generalization reproduction for the FINAL Fair 10:10 model
# (grpo_fair_tag10_tar10). Runs Full single-pass then Sliding-window(60s),
# 4 shards on GPU 0,1,2,3, merging each. Mirrors run_castella_v4_jaccard*.sh.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

BASE="Tuned/Qwen2-Audio_sft_sweep_tag10_tar10"
CKPT="Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth"
GPUS=(0 1 2 3)
mkdir -p logs

run_eval () {  # $1=mode_tag  $2=extra_args
  local TAG="$1" EXTRA="$2"
  local OUT="Eval/castella_fair_tag10_tar10${TAG}"
  mkdir -p "$OUT"
  echo "[$(date +%T)] === ${TAG:-full} : launching 4 shards on GPU ${GPUS[*]} ==="
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python eval_castella.py \
      --model_path "$BASE" --ckpt "$CKPT" \
      --output "$OUT/shard$i.json" $EXTRA \
      --shard $i --num_shards 4 --batch_size 4 \
      > "logs/castella_fair${TAG}_shard$i.log" 2>&1 &
  done
  wait
  echo "[$(date +%T)] === ${TAG:-full} : merging ==="
  python eval_castella.py --merge \
    --merge_inputs "$OUT"/shard0.json "$OUT"/shard1.json "$OUT"/shard2.json "$OUT"/shard3.json \
    --merge_output "$OUT/metrics.json" \
    > "logs/castella_fair${TAG}_merge.log" 2>&1
  echo "[$(date +%T)] === ${TAG:-full} : DONE ==="
  cat "logs/castella_fair${TAG}_merge.log"
}

run_eval ""            ""
run_eval "_sliding60"  "--sliding --seg_len 60"

echo "[$(date +%T)] ALL CASTELLA FAIR EVALS DONE"
