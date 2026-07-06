#!/bin/bash
# Wait for GPU 4 to be free from ray process, then launch GRPO 10k

echo "[$(date)] Waiting for GPU 4 (PID 2349157) to free up..."

while nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 4 | grep -q 2349157; do
    sleep 60
done

echo "[$(date)] GPU 4 is free! Launching GRPO 10k training..."

cd /home/irteam/Qwen2Audio-GRPO
CUDA_VISIBLE_DEVICES=4,5,6,7 /opt/conda/envs/qwen2audio-grpo/bin/python -m torch.distributed.run \
    --nproc_per_node=4 --master_port=29510 \
    grpo_audio.py --config-name grpo_config_10k

echo "[$(date)] GRPO 10k training finished (exit code: $?)"
