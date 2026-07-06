#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
LG=logs/faithful_v3cot.log
lg(){ echo "[$(date '+%T')] $*"; }
freem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1; }

lg "wait DAQA done (GPU 6,7 free)"
while :; do m6=$(freem 6); m7=$(freem 7); [ "$m6" -lt 3000 ] && [ "$m7" -lt 3000 ] && break; sleep 30; done
sleep 10
lg "launch 72B judge (TP2 :8002) on 6,7"
CUDA_VISIBLE_DEVICES=6,7 nohup /opt/conda/envs/tracecal_rl/bin/vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_faithful.log 2>&1 &
disown
for i in $(seq 1 90); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 20; done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B || { lg "server NOT up"; exit 1; }
lg "server up"
conda activate qwen2audio-grpo
for d in grpo_v3cot_tag10_tar10 grpo_fair_tag10_tar10; do
  lg "judge_2axis on $d"
  python _scripts/judge_2axis.py --trea_dir "Eval/$d/trea" --output "Eval/$d/trea/judge_2axis_v3.json" --label "$d" --concurrency 48 >> $LG 2>&1
done
lg "=== TREA 2-axis 비교 (audio-incon / answer-incon) ==="
python3 - <<'PY'
import json
for d in ['grpo_fair_tag10_tar10','grpo_v3cot_tag10_tar10']:
    r=json.load(open(f'Eval/{d}/trea/judge_2axis_v3.json'))
    items=r if isinstance(r,list) else r.get('items',r.get('results',[]))
    n=len(items)
    A=100*sum(1 for x in items if str(x.get('T'))=='False')/n
    R=100*sum(1 for x in items if str(x.get('R'))=='False')/n
    print(f"{d}: n={n} audio-incon {A:.1f}% answer-incon {R:.1f}%")
PY
lg "DONE"
