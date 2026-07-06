#!/bin/bash
# Re-eval canonical 20:20 TSQA with CURRENT eval_tsqa.py (06-18 parser) to fix the
# parser-version mismatch (canonical was scored 06-17 w/ old parser -> 73 no_match).
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
ST=STATUS_2020.md
log(){ echo "[$(date '+%m-%d %T')] TSQARECHK $*" >> "$ST"; }
log "waiting for a free GPU"
FREEG=-1
while true; do
  for g in 0 1 2 3; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null)
    if [ -n "$u" ] && [ "$u" -lt 5000 ]; then
      sleep 30
      u2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null)
      if [ -n "$u2" ] && [ "$u2" -lt 5000 ]; then FREEG=$g; break; fi
    fi
  done
  [ "$FREEG" -ge 0 ] && break
  sleep 30
done
log "GPU $FREEG free; re-running canonical TSQA"
CUDA_VISIBLE_DEVICES=$FREEG python eval_tsqa.py \
  --model_path Tuned/Qwen2-Audio_sft_scale_tag20_tar20 \
  --ckpt Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth \
  --output Eval/tsqa_recheck_2020.json --explicit_task --batch_size 1 \
  > Eval/tsqa_recheck_2020.log 2>&1
R=$(grep -E "TSQA overall" Eval/tsqa_recheck_2020.log | tail -1)
log "DONE: $R"
