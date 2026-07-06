#!/bin/bash
# Usage: run_scale_pipeline.sh <point e.g. tag20_tar20> <g0> <g1> <g2> <g3>
# merge LoRA -> GRPO (4 gpu) -> eval. Assumes SFT ckpt already exists.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
P=$1; G0=$2; G1=$3; G2=$4; G3=$5
LOG=logs; GPUS="$G0,$G1,$G2,$G3"
PORT=$((29600 + G0))

SFT_CKPT=$(ls -td Tuned/sft_scale_${P}/*/checkpoint_0.pth | head -1)
BASE=Tuned/Qwen2-Audio_sft_scale_${P}
echo "[pipe $P] merge $(date +%T)  sft_ckpt=$SFT_CKPT"
CUDA_VISIBLE_DEVICES=$G0 python merge_lora.py --sft-ckpt "$SFT_CKPT" --output "$BASE" --save-hf \
  > $LOG/merge_scale_${P}.log 2>&1
echo "[pipe $P] GRPO $(date +%T)"
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=$PORT \
  grpo_audio.py --config-path configs --config-name grpo_scale_${P} \
  > $LOG/grpo_scale_${P}.log 2>&1
GRPO_CKPT=$(ls -td Tuned/grpo_scale_${P}/*/checkpoint_0.pth | head -1)
echo "[pipe $P] eval $(date +%T)  grpo_ckpt=$GRPO_CKPT"
bash eval_one.sh "$BASE" "$GRPO_CKPT" "Eval/grpo_scale_${P}" $G0 $G1 $G2 $G3 \
  > $LOG/eval_scale_${P}.log 2>&1
echo "[pipe $P] ALL DONE $(date +%T)"
tail -7 $LOG/eval_scale_${P}.log
