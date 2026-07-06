#!/bin/bash
# Wait for ANY 2 free GPUs, launch 72B (TP2), run DAQA 2-axis judge on GRA(SFT) preds.
source /opt/conda/etc/profile.d/conda.sh
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_2axis_gra.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }

# find 2 free GPUs (<5GB used)
find_free(){
  python3 - <<'PY'
import subprocess
out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used","--format=csv,noheader,nounits"]).decode()
free=[l.split(",")[0].strip() for l in out.strip().splitlines() if int(l.split(",")[1])<5000]
print(",".join(free[:2]) if len(free)>=2 else "")
PY
}
lg "wait for 2 free GPUs"
while :; do G=$(find_free); [ -n "$G" ] && break; sleep 60; done
sleep 10
lg "free GPUs = $G; launching 72B (TP2)"
CUDA_VISIBLE_DEVICES=$G nohup /opt/conda/envs/tracecal_rl/bin/vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_gra.log 2>&1 &
disown
lg "wait :8002"
for i in $(seq 1 90); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" && break; sleep 20; done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" || { lg "server NOT up, abort"; exit 1; }
lg "server up; DAQA 2-axis judge on GRA(SFT) preds (full)"
conda activate qwen2audio-grpo
python _scripts/judge_2axis_daqa.py --results Eval/daqa_mcq_gra_sft.json/daqa_results.json \
  --output Eval/daqa_2axis/gra_sft_2axis.json --label gra_sft --concurrency 48 >> "$LG" 2>&1
lg "===== GRA DAQA 2-axis DONE ====="
echo "[$(date '+%m-%d %T')] DAQA2AXIS-GRA DONE" >> STATUS_2020.md
