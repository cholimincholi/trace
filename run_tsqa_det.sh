#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CANO_BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
CANO_CK=Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth
mkdir -p Eval/tsqa_det

echo "[tsqa-det] batch1 결정론 시작 $(date +%T)"
CUDA_VISIBLE_DEVICES=0 python eval_tsqa.py --model_path "$RAW" --no_lora --no_think --batch_size 1 \
  --output Eval/tsqa_det/raw > Eval/tsqa_det/raw.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_tsqa.py --model_path "$CANO_BASE" --ckpt "$CANO_CK" --explicit_task --batch_size 1 \
  --output Eval/tsqa_det/canonical > Eval/tsqa_det/canonical.log 2>&1 &
wait
echo "[tsqa-det] eval 완료 $(date +%T)"

echo ""; echo "######## 결정론 TSQA (exact + nearest) ########"
for n in raw canonical; do
  echo ""; echo "===== $n ====="
  python3 rescore_tsqa_nearest.py Eval/tsqa_det/$n/tsqa_results.json
  echo "  no_match: $(python3 -c "import json;print(json.load(open('Eval/tsqa_det/$n/tsqa_summary.json')).get('no_match'))")"
done
echo "=== TSQA DET DONE $(date +%T) ==="
