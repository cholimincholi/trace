#!/bin/bash
# LANE B = GPU 4,5,6,7
# 30:30 SFT (already running here) -> [free] -> merge+GRPO+eval 20:20 -> merge+GRPO+eval 30:30
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

wait_ckpt() { until ls Tuned/$1/*/checkpoint_0.pth >/dev/null 2>&1; do sleep 60; done; }
wait_gpu_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4 | tr -d ' ')" -gt 2000 ]; do sleep 30; done; }

echo "[laneB] wait 30:30 SFT (frees this lane) $(date +%T)"
wait_ckpt sft_scale_tag30_tar30
wait_ckpt sft_scale_tag20_tar20   # needed for 20:20 pipeline (already done earlier)
sleep 60; wait_gpu_free
echo "[laneB] pipeline 20:20 $(date +%T)"
bash run_scale_pipeline.sh tag20_tar20 4 5 6 7
echo "[laneB] pipeline 30:30 $(date +%T)"
bash run_scale_pipeline.sh tag30_tar30 4 5 6 7
echo "[laneB] ALL DONE $(date +%T)"
