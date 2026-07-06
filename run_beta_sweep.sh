#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json

run_one () {  # $1=tag(0p5)
  local b=$1
  echo "===== [beta=$b] GRPO $(date +%T) ====="
  env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29600 \
    grpo_audio.py --config-path configs --config-name grpo_fair_beta$b
  local CK=$(ls -t Tuned/grpo_fair_beta$b/*/checkpoint_0.pth | head -1)
  echo "[beta=$b] GRPO done $CK $(date +%T)"
  local O=Eval/abl_beta$b; mkdir -p "$O"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
      --model_path "$JBASE" --ckpt "$CK" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "$UNAV" --model_path "$JBASE" --ckpt "$CK" --output "$O/unav_real.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=5 python eval_trea.py --model_path "$JBASE" --ckpt "$CK" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  wait
  echo "[beta=$b] eval done $(date +%T)"
}

run_one 0p5
run_one 2p0
run_one 4p0
echo "===== BETA SWEEP DONE $(date +%T) ====="
