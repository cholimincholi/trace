#!/bin/bash
# Launch Qwen2.5-72B-Instruct via vLLM for MGALA paraphrase pipeline.
# Uses GPU 0-3 (tensor-parallel=4) — make sure no other job holds these.
set -u
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

PORT=8010
MODEL="Qwen/Qwen2.5-72B-Instruct"
LOG="/home1/irteam/Qwen2Audio-GRPO/logs/vllm_72b_mgala.log"

echo "[$(date +%F\ %T)] Launching vLLM Qwen2.5-72B-Instruct on GPU 0-3, port=$PORT" | tee "$LOG"
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup vllm serve "$MODEL" \
    --tensor-parallel-size 4 \
    --port $PORT \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85 \
    --enforce-eager \
    >> "$LOG" 2>&1 &
disown
echo "PID=$!  | tail -f $LOG"
echo "Wait for 'Application startup complete', then run:"
echo "  python _DATASETS/paraphrase_qwen72b.py --test 200"
