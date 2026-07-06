#!/bin/bash
# After current queue (GRASEQA ALL DONE): full DAQA eval, raw(no_think) vs 20:20 TRACE.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LOG=logs/daqa_eval.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LOG"; }
lg "waiting for GRASEQA ALL DONE"
until grep -q "GRASEQA ALL DONE" STATUS_2020.md 2>/dev/null; do sleep 60; done
lg "current queue done; freeing GPU"
pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
for i in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 3000 ] && break; sleep 10; done
lg "DAQA full eval: raw(GPU0) + 20:20 TRACE(GPU1)"
CUDA_VISIBLE_DEVICES=0 python eval_daqa.py --model_path "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a" --no_lora --no_think   --output Eval/daqa_raw.json > Eval/daqa_raw.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_daqa.py --model_path "Tuned/Qwen2-Audio_sft_scale_tag20_tar20" --ckpt "Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth" --explicit_task   --output Eval/daqa_trace2020.json > Eval/daqa_trace2020.log 2>&1 &
wait
lg "DAQA DONE"
echo "[$(date '+%m-%d %T')] DAQA ALL DONE" >> STATUS_2020.md
