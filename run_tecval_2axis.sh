#!/bin/bash
# Wait for 72B vLLM (:8002), then run 2-axis consistency judge on TEC-val for
# timeline SFT and timeline GRPO. Judge client runs from qwen2audio-grpo.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
OUT=Eval/tecval_2axis; mkdir -p "$OUT"
echo "[2axis] waiting for 72B server $(date +%T)"
for i in $(seq 1 120); do
  curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" && break
  sleep 15
done
curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q "72B" || { echo "[2axis] server NOT up, abort"; exit 1; }
echo "[2axis] server up $(date +%T)"

python _scripts/judge_2axis_tecval.py --eval_dir Eval/tecval_timeline_sft \
  --output "$OUT/sft_2axis.json" --label "TEC-val timeline SFT" 2>&1 | tee "$OUT/sft.log"
python _scripts/judge_2axis_tecval.py --eval_dir Eval/tecval_timeline_grpo \
  --output "$OUT/grpo_2axis.json" --label "TEC-val timeline GRPO" 2>&1 | tee "$OUT/grpo.log"
echo "===== TEC-val 2-axis DONE $(date +%T) ====="
