#!/bin/bash
# 72B on GPU 0,1 -> DAQA T-grounding (GT narrative + semantic) for TRACE and GRA.
source /opt/conda/etc/profile.d/conda.sh
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_grounding.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }
lg "launch 72B on GPU 0,1"
CUDA_VISIBLE_DEVICES=0,1 nohup /opt/conda/envs/tracecal_rl/bin/vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_ground.log 2>&1 &
disown
for i in $(seq 1 90); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 20; done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B || { lg "server NOT up"; exit 1; }
lg "server up; grounding TRACE"
conda activate qwen2audio-grpo
mkdir -p Eval/daqa_grounding
python _scripts/daqa_grounding.py --results Eval/daqa_mcq_trace2020.json/daqa_results.json \
  --output Eval/daqa_grounding/trace.json --label TRACE --concurrency 64 >> "$LG" 2>&1
lg "grounding GRA"
python _scripts/daqa_grounding.py --results Eval/daqa_mcq_gra_sft.json/daqa_results.json \
  --output Eval/daqa_grounding/gra.json --label GRA --concurrency 64 >> "$LG" 2>&1
lg "===== DAQA grounding DONE ====="
echo "[$(date '+%m-%d %T')] DAQA-GROUNDING DONE" >> STATUS_2020.md
