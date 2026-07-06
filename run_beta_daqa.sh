#!/bin/bash
# beta-sweep DAQA (MCQ, full 19999) on free GPU 0,1. beta0p5/2p0/4p0.
# beta1 (canonical)=48.25, beta0 (answeronly)=48.74 already measured.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/beta_daqa.log
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }

run(){ # name ckpt gpu
  CUDA_VISIBLE_DEVICES=$3 python eval_daqa.py --model_path "$GRA" --ckpt "$2" \
    --explicit_task --mcq --batch_size 16 \
    --output "Eval/daqa_mcq_$1.json" > "Eval/daqa_mcq_$1.log" 2>&1
  lg "DONE $1 -> $(grep -oE 'overall: [0-9.]+%' Eval/daqa_mcq_$1.log | tail -1)"
}

lg "===== START beta DAQA sweep (GPU 0,1) ====="
run beta0p5 "Tuned/grpo_2020_beta0p5/202606210806/checkpoint_0.pth" 0 &
run beta2p0 "Tuned/grpo_2020_beta2p0/202606211013/checkpoint_0.pth" 1 &
wait
lg "first two done; beta4p0 on GPU0"
run beta4p0 "Tuned/grpo_2020_beta4p0/202606211222/checkpoint_0.pth" 0
lg "===== beta DAQA ALL DONE ====="
echo "[$(date '+%m-%d %T')] BETADAQA DONE" >> STATUS_2020.md
