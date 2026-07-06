#!/bin/bash
# args: GPUS BASE PORT cfg1 cfg2 ...
GPUS=$1; BASE=$2; PORT=$3; shift 3
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
for cfg in "$@"; do
  echo "===== SFT $cfg (GPU $GPUS) $(date +%T) ====="
  env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=$PORT \
    train.py --config-path configs --config-name $cfg
  CKPT=$(ls -t Tuned/${cfg}/*/checkpoint_0.pth 2>/dev/null | head -1)
  [ -z "$CKPT" ] && { echo "NO CKPT $cfg"; continue; }
  echo "===== EVAL $cfg $(date +%T) ====="
  O=Eval/$cfg; mkdir -p $O
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((BASE+i)) python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
      --model_path "$RAW" --ckpt "$CKPT" --output $O/cm_test_shard$i.json --explicit_task > $O/cm$i.log 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=$BASE python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
    --model_path "$RAW" --ckpt "$CKPT" --output $O/unav.json --explicit_task > $O/unav.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$((BASE+1)) python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
    --model_path "$RAW" --ckpt "$CKPT" --output $O/tut.json --explicit_task > $O/tut.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$((BASE+2)) python eval_trea.py --model_path "$RAW" --ckpt "$CKPT" --output $O/trea --explicit_task > $O/trea.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$((BASE+3)) python eval_mmau_temporal.py --ckpt "$CKPT" --output $O/mmau_ter --explicit_task > $O/mmau_ter.log 2>&1 &
  wait
  echo "===== $cfg DONE $(date +%T) ====="
done
echo "=== HALF [$@] DONE $(date +%T) ==="
