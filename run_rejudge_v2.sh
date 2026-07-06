#!/bin/bash
# Re-judge ALL consistency (TREA SFT/GRPO + DAQA TRACE/GRA) with unified v2 criterion.
source /opt/conda/etc/profile.d/conda.sh
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/rejudge_v2.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }
G="6,7"
lg "using GPU $G (squeeze onto partially-used GPUs, low mem-util)"
CUDA_VISIBLE_DEVICES=$G nohup /opt/conda/envs/tracecal_rl/bin/vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.55 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_v2.log 2>&1 &
disown
for i in $(seq 1 90); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" && break; sleep 20; done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" || { lg "server NOT up"; exit 1; }
lg "server up; re-judging 4 sets (v2)"
conda activate qwen2audio-grpo
mkdir -p Eval/consistency_v2
run(){ lg "judge $1"; python _scripts/judge_consistency_v2.py --input "$2" --output "Eval/consistency_v2/$1.json" --label "$1" --concurrency 48 >> "$LG" 2>&1; }
run trea_sft   Eval/trea_2axis/sft_2axis.json
run trea_grpo  Eval/trea_2axis/grpo_2axis.json
run daqa_trace Eval/daqa_2axis/trace2020_2axis.json
run daqa_gra   Eval/daqa_mcq_gra_sft.json/daqa_results.json
lg "===== REJUDGE v2 ALL DONE ====="
echo "[$(date '+%m-%d %T')] REJUDGE-V2 DONE" >> STATUS_2020.md
