#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
cd /home1/irteam/Qwen2Audio-GRPO
ST=STATUS_2020.md; VLLM_BIN=/opt/conda/envs/tracecal_rl/bin/vllm
log(){ echo "[$(date '+%m-%d %T')] ORCH $*" >> "$ST"; }
# 1) wait sequential eval done
log "waiting for sequential EVAL done"
until grep -q "RSM sequential EVAL done" "$ST" 2>/dev/null; do sleep 20; done
log "sequential done; pausing queue for recount"
# 2) stop master + the no-think SFT it is about to/just launched
kill 3184406 2>/dev/null
pkill -9 -f "config-name sft_2020_nothink" 2>/dev/null
sleep 8
# 3) free GPU
pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
for i in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 2000 ] && break; sleep 8; done
# 4) 72B up
CUDA_VISIBLE_DEVICES=0,1 nohup $VLLM_BIN serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_orch.log 2>&1 &
disown
for i in $(seq 1 50); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
log "72B up; running recount"
# 5) recount
python _scripts/recount_distinct.py --eval_dir Eval/grpo_scale_tag20_tar20/tecval --output Eval/recount_distinct_2020.json > Eval/recount_distinct_2020.log 2>&1
log "recount DONE -> Eval/recount_distinct_2020.log"
# 6) resume remaining queue (tail frees the 72B then trains)
nohup bash run_2020_tail.sh >> logs/run_2020_tail_master.log 2>&1 &
disown
log "tail (no-think/free-CoT/WAVE3) relaunched"
