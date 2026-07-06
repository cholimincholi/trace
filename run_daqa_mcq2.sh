#!/bin/bash
# Remaining 5 DAQA-MCQ models at larger batch (16, ~2x). Waits for wave1
# eval_daqa to finish (poll), then GPU 0-3.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_mcq2.log
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }

lg "wait for wave1 eval_daqa to finish"
while pgrep -f "eval_daqa.py --model" >/dev/null 2>&1; do sleep 60; done
sleep 15
lg "wave1 done; starting remaining 5 at batch_size 16"

JOBS=(
"joint10k|$GRA|Tuned/grpo_2020_joint10k/202606211428/checkpoint_0.pth"
"sequential|Tuned/Qwen2-Audio_sft_2020_seqB_tar|NONE"
"continued5k|Tuned/Qwen2-Audio_sft_2020_continued5k|NONE"
"tagonly|Tuned/Qwen2-Audio_sft_2020_seqA_tag|NONE"
"gra_sft|$GRA|NONE"
)
lg "===== START MCQ2, ${#JOBS[@]} jobs (batch16) ====="
i=0
for e in "${JOBS[@]}"; do
  IFS='|' read -r name mp ck <<< "$e"
  gpu=$((i%4))
  ckf=""; [ "$ck" != "NONE" ] && ckf="--ckpt $ck"
  lg "slot GPU$gpu: $name"
  CUDA_VISIBLE_DEVICES=$gpu python eval_daqa.py --model_path "$mp" $ckf --explicit_task --mcq --batch_size 16 \
    --output "Eval/daqa_mcq_${name}.json" > "Eval/daqa_mcq_${name}.log" 2>&1 &
  i=$((i+1))
  [ $((i%4)) -eq 0 ] && wait
done
wait
lg "===== MCQ2 ALL DONE ====="
echo "[$(date '+%m-%d %T')] DAQAMCQ2 DONE" >> STATUS_2020.md
