#!/bin/bash
# Wait for GPU 6,7 to free (TAR-only eval), launch 72B, run DAQA 2-axis judge on TRACE.
source /opt/conda/etc/profile.d/conda.sh
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_2axis.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }
freem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1; }

lg "wait for GPU 6,7 free (TAR-only eval)"
while :; do m6=$(freem 6); m7=$(freem 7); [ "$m6" -lt 3000 ] && [ "$m7" -lt 3000 ] && break; sleep 60; done
sleep 10
lg "GPU 6,7 free; launching 72B (TP2 :8002)"
CUDA_VISIBLE_DEVICES=6,7 nohup /opt/conda/envs/tracecal_rl/bin/vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_daqa.log 2>&1 &
disown
lg "wait for :8002"
for i in $(seq 1 90); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" && break; sleep 20; done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" || { lg "server NOT up, abort"; exit 1; }
lg "server up; DAQA 2-axis judge on trace2020 (full 19999)"
conda activate qwen2audio-grpo
python _scripts/judge_2axis_daqa.py --results Eval/daqa_mcq_trace2020.json/daqa_results.json \
  --output Eval/daqa_2axis/trace2020_2axis.json --label trace2020 --concurrency 48 >> "$LG" 2>&1
lg "===== DAQA 2-axis DONE ====="
echo "[$(date '+%m-%d %T')] DAQA2AXIS DONE" >> STATUS_2020.md
