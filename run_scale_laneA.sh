#!/bin/bash
# LANE A = GPU 0,1,2,3
# 20:20 SFT (already running here) -> [free] -> 50:50 SFT -> merge+GRPO+eval 50:50
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

wait_ckpt() { until ls Tuned/$1/*/checkpoint_0.pth >/dev/null 2>&1; do sleep 60; done; }
wait_gpu_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')" -gt 2000 ]; do sleep 30; done; }

echo "[laneA] wait 20:20 SFT $(date +%T)"
wait_ckpt sft_scale_tag20_tar20
sleep 60; wait_gpu_free
echo "[laneA] 50:50 SFT START $(date +%T)"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29553 \
  train.py --config-path configs --config-name sft_scale_tag50_tar50 \
  > logs/sft_scale_tag50_tar50.log 2>&1
echo "[laneA] 50:50 SFT DONE, pipeline $(date +%T)"
bash run_scale_pipeline.sh tag50_tar50 0 1 2 3
echo "[laneA] ALL DONE $(date +%T)"
