#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
CUDA_VISIBLE_DEVICES=1 python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_sweep_tag10_tar10 --ckpt Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth --explicit_task --mcq --batch_size 16 --output Eval/daqa_mcq_scale10.json > Eval/daqa_mcq_scale10.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_scale_tag30_tar30 --ckpt Tuned/grpo_scale_tag30_tar30/202606171931/checkpoint_0.pth --explicit_task --mcq --batch_size 16 --output Eval/daqa_mcq_scale30.json > Eval/daqa_mcq_scale30.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_scale_tag50_tar50 --ckpt Tuned/grpo_scale_tag50_tar50/202606171845/checkpoint_0.pth --explicit_task --mcq --batch_size 16 --output Eval/daqa_mcq_scale50.json > Eval/daqa_mcq_scale50.log 2>&1 &
wait
echo "[$(date '+%m-%d %T')] SCALE-DAQA DONE" >> STATUS_2020.md
