#!/bin/bash
# Full DAQA in R1-AQA MCQ format (--mcq) for all models. Waits for old batch's
# GRA-eval jobs to finish (polls processes, no marker grep), then 8-GPU flat.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_mcq.log
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }

lg "GPU free; starting MCQ DAQA"

# name|model_path|ckpt(NONE)|extra_flags
JOBS=(
"trace2020|$GRA|Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth|--explicit_task"
"freecot|Tuned/Qwen2-Audio_sft_2020_freecot|Tuned/grpo_2020_freecot/202606220135/checkpoint_0.pth|--explicit_task"
"answeronly|$GRA|Tuned/grpo_2020_answeronly/202606210319/checkpoint_0.pth|--explicit_task"
"nojaccard|$GRA|Tuned/grpo_2020_nojaccard/202606212048/checkpoint_0.pth|--explicit_task"
"joint10k|$GRA|Tuned/grpo_2020_joint10k/202606211428/checkpoint_0.pth|--explicit_task"
"sequential|Tuned/Qwen2-Audio_sft_2020_seqB_tar|NONE|--explicit_task"
"continued5k|Tuned/Qwen2-Audio_sft_2020_continued5k|NONE|--explicit_task"
"tagonly|Tuned/Qwen2-Audio_sft_2020_seqA_tag|NONE|--explicit_task"
"gra_sft|$GRA|NONE|--explicit_task"
)
lg "===== START MCQ, ${#JOBS[@]} jobs ====="
i=0
for e in "${JOBS[@]}"; do
  IFS='|' read -r name mp ck flags <<< "$e"
  gpu=$((i%4))
  ckf=""; [ "$ck" != "NONE" ] && ckf="--ckpt $ck"
  lg "slot GPU$gpu: $name"
  CUDA_VISIBLE_DEVICES=$gpu python eval_daqa.py --model_path "$mp" $ckf $flags --mcq \
    --output "Eval/daqa_mcq_${name}.json" > "Eval/daqa_mcq_${name}.log" 2>&1 &
  i=$((i+1))
  [ $((i%4)) -eq 0 ] && wait
done
wait
lg "===== MCQ ALL DONE ====="
echo "[$(date '+%m-%d %T')] DAQAMCQ DONE" >> STATUS_2020.md
