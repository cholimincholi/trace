#!/bin/bash
# Wait (by PID, no self-grep) for the 3 running evals to finish, then 72B + judges
# for the full-vs-partial inconsistency comparison.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
ROOT=/home1/irteam/Qwen2Audio-GRPO; cd "$ROOT"
ST="$ROOT/STATUS_2020.md"
log(){ echo "[$(date '+%m-%d %T')] CMP2 $*" >> "$ST"; }

log "wait for evals (beta4p0 trea/tsqa + answerseg tecval) by PID"
for p in 3085770 3085771 3096222; do while ps -p $p >/dev/null 2>&1; do sleep 20; done; done
log "evals done; freeing GPU + 72B up"
pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "vllm serve Qwen" 2>/dev/null
for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 2000 ] && break; sleep 8; done
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 \
  --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager \
  --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_cmp.log 2>&1 &
disown
for i in $(seq 1 50); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
log "72B up; judging answerseg TEC-2axis + TREA-2axis"
python _scripts/judge_2axis_tecval.py --eval_dir Eval/grpo_2020_answerseg/tecval \
  --output Eval/grpo_2020_answerseg/tecval_2axis.json --label partial-answerseg \
  > Eval/grpo_2020_answerseg/tec2axis.log 2>&1
python _scripts/judge_2axis.py --trea_dir Eval/grpo_2020_answerseg/trea \
  --output Eval/grpo_2020_answerseg/trea/judge_2axis.json --label partial-answerseg \
  > Eval/grpo_2020_answerseg/trea/judge_2axis.log 2>&1
log "===== COMPARISON DONE ====="
