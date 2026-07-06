#!/bin/bash
# Eval 20:20 TAG-only SFT (sequential stage A merged) when the tail queue finishes.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
ST=STATUS_2020.md; M="Tuned/Qwen2-Audio_sft_2020_seqA_tag"; O="Eval/sft_2020_seqA_tag"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"; VAL="_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json"
log(){ echo "[$(date '+%m-%d %T')] SEQAEVAL $*" >> "$ST"; }
log "waiting for tail queue (TAIL ALL DONE) then free GPU"
until grep -q "TAIL ALL DONE" "$ST" 2>/dev/null; do sleep 60; done
# ensure GPUs free (72B from WAVE3 may linger)
pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
for i in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 3000 ] && break; sleep 10; done
mkdir -p "$O"
log "running TAG-only eval (CM/UnAV/TREA/TSQA, ckpt=null)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$M" --output "$O/cm_test_shard${i}.json" --explicit_task > "$O/cm$i.log" 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$M" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$M" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$M" --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
wait
log "TAG-only eval DONE -> $O"
