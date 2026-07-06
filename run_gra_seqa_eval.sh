#!/bin/bash
# After tail queue done: eval GRA SFT base (CM/UnAV/TREA/TSQA) + finish seqA TSQA.
# Logs to its OWN file (NOT STATUS) to avoid self-grep early-trigger.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LOG=logs/gra_seqa_eval.log
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"; GO="Eval/sft_scale_tag20_tar20"
SQ="Tuned/Qwen2-Audio_sft_2020_seqA_tag"; SO="Eval/sft_2020_seqA_tag"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LOG"; }
lg "waiting for tail queue done"
until grep -q "TAIL ALL DONE" STATUS_2020.md 2>/dev/null; do sleep 60; done
lg "tail done; freeing GPU"
pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
for i in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 3000 ] && break; sleep 10; done
mkdir -p "$GO"
lg "GRA SFT base eval (CM/UnAV/TREA/TSQA, ckpt=null)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$GRA" --output "$GO/cm_test_shard${i}.json" --explicit_task > "$GO/cm$i.log" 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$GRA" --output "$GO/unav_real.json" --explicit_task > "$GO/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$GRA" --output "$GO/trea" --explicit_task > "$GO/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$GRA" --output "$GO/tsqa.json" --explicit_task --batch_size 1 > "$GO/tsqa.log" 2>&1 &
# seqA TSQA (CM/UnAV/TREA already done) on GPU3
CUDA_VISIBLE_DEVICES=3 python eval_tsqa.py --model_path "$SQ" --output "$SO/tsqa.json" --explicit_task --batch_size 1 > "$SO/tsqa.log" 2>&1 &
wait
lg "GRA base + seqA TSQA DONE"
echo "[$(date '+%m-%d %T')] GRASEQA ALL DONE" >> STATUS_2020.md
