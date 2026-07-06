#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
echo "[1] no-think SFT (4-7) $(date +%T)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29591 \
  train.py --config-path configs --config-name sft_fair_nothink
CK=$(ls -t Tuned/sft_fair_nothink/*/checkpoint_0.pth | head -1)
echo "[1] done $CK $(date +%T)"
O=Eval/abl_nothink; mkdir -p "$O"
echo "[2] eval (no_think 프롬프트로) $(date +%T)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
    --model_path "$RAW" --ckpt "$CK" --output "$O/cm_test_shard$i.json" > "$O/cm$i.log" 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "$UNAV" --model_path "$RAW" --ckpt "$CK" --output "$O/unav_real.json" > "$O/unav_real.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_trea.py --model_path "$RAW" --ckpt "$CK" --no_think --output "$O/trea" > "$O/trea.log" 2>&1 &
wait
echo "===== NOTHINK DONE $(date +%T) ====="
