#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
GPUS=0,1,6,7
BASE=Tuned/Qwen2-Audio_sft_v1c_tag10_tar10

note(){ echo "[v1c-pipe $(date +%H:%M:%S)] $1"; }

# 1) wait SFT ckpt
note "wait SFT v1c ckpt"
until ls Tuned/sft_v1c_tag10_tar10/*/checkpoint_0.pth >/dev/null 2>&1; do sleep 60; done
SFT_CK=$(ls -td Tuned/sft_v1c_tag10_tar10/*/checkpoint_0.pth | head -1)
sleep 30
note "SFT done: $SFT_CK"

# 2) merge
note "merge LoRA -> $BASE"
CUDA_VISIBLE_DEVICES=0 python merge_lora.py --sft-ckpt "$SFT_CK" --output "$BASE" --save-hf > logs/merge_v1c.log 2>&1
note "merge done"

# 3) GRPO
note "GRPO start (~3h)"
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29572 \
  grpo_audio.py --config-path configs --config-name grpo_v1c_tag10_tar10 > logs/grpo_v1c.log 2>&1
GRPO_CK=$(ls -td Tuned/grpo_v1c_tag10_tar10/*/checkpoint_0.pth | head -1)
note "GRPO done: $GRPO_CK"

# 4) eval CM/UnAV/TUT/TREA/MMAU/TSQA
note "eval (CM/UnAV/TUT/TREA/MMAU/TSQA)"
bash eval_one.sh "$BASE" "$GRPO_CK" Eval/grpo_v1c_tag10_tar10 0 1 6 7 > logs/eval_v1c.log 2>&1
note "eval_one done"

# 5) DAQA 4-shard 고속 (mcq, explicit_task, batch16)
note "ALL DONE"
