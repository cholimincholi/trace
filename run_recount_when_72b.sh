#!/bin/bash
# Wait until a 72B server is up (WAVE3 judges bring one up), then run the
# distinct-source recount validation. Non-destructive (no GPU training use).
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
cd /home1/irteam/Qwen2Audio-GRPO
# poll for 72B (could be hours, until WAVE3)
while true; do
  curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break
  sleep 60
done
sleep 20  # let it settle
python _scripts/recount_distinct.py --eval_dir Eval/grpo_scale_tag20_tar20/tecval \
  --output Eval/recount_distinct_2020.json > Eval/recount_distinct_2020.log 2>&1
echo "[recount done $(date +%T)]" >> Eval/recount_distinct_2020.log
