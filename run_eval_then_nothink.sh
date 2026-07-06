#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
BASE=_DATASETS/_temporal_audit
INPUTS="$BASE/temporal_json/count_mcq.json $BASE/temporal_json/MMAU-Temporal.json"

echo "[chain] waiting for 50k think SFT to finish..."
while pgrep -f "config-name sft_fair_tag30_tar10poly10" >/dev/null; do sleep 30; done
CKPT=$(ls -t Tuned/sft_fair_tag30_tar10poly10/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "[chain] 50k SFT done. ckpt=$CKPT"
[ -z "$CKPT" ] && { echo "[chain] NO CKPT, abort"; exit 1; }

echo "[chain] EVAL on GPU 0-1 (count-MCQ+MMAU, TREA)"
CUDA_VISIBLE_DEVICES=0 python eval_temporal_mcq.py --ckpt "$CKPT" --explicit_task \
  --inputs $INPUTS --base_dir $BASE --output Eval/temporal_mcq_50k_think > logs/eval_50k_countmmau.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --ckpt "$CKPT" --explicit_task \
  --output Eval/trea_50k_think > logs/eval_50k_trea.log 2>&1 &
wait
echo "[chain] EVAL DONE"

echo "[chain] launching poly-only no_think SFT on GPU 0-3"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29551 \
  train.py --config-path configs --config-name sft_poly_mmau_10k_nothink
echo "=== POLY NOTHINK SFT DONE ==="
