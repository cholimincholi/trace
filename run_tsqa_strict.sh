#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CANO_BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
CANO_CK=Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth
C3_BASE=Tuned/Qwen2-Audio_sft_count3_tag10_tar10
C3_CK=Tuned/grpo_count3_tag10_tar10/202606161202/checkpoint_0.pth
mkdir -p Eval/tsqa_strict

echo "[strict] 시작 $(date +%T)"
# raw baseline: no_think + strict -> GPU0
CUDA_VISIBLE_DEVICES=0 python eval_tsqa.py --model_path "$RAW" --no_lora --no_think --strict_option \
  --output Eval/tsqa_strict/raw > Eval/tsqa_strict/raw.log 2>&1 &
# canonical TRACE: think + strict -> GPU1
CUDA_VISIBLE_DEVICES=1 python eval_tsqa.py --model_path "$CANO_BASE" --ckpt "$CANO_CK" --explicit_task --strict_option \
  --output Eval/tsqa_strict/canonical > Eval/tsqa_strict/canonical.log 2>&1 &
# count3 GRPO: think + strict -> GPU2
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$C3_BASE" --ckpt "$C3_CK" --explicit_task --strict_option \
  --output Eval/tsqa_strict/count3 > Eval/tsqa_strict/count3.log 2>&1 &
wait
echo "[strict] eval 완료 $(date +%T)"

echo ""; echo "######## 2번(strict 프롬프트) 결과 + 거기에 nearest 추가채점 ########"
for n in raw canonical count3; do
  echo ""; echo "===== $n (strict) ====="
  python3 rescore_tsqa_nearest.py Eval/tsqa_strict/$n/tsqa_results.json
  echo "  no_match: $(python3 -c "import json;print(json.load(open('Eval/tsqa_strict/$n/tsqa_summary.json')).get('no_match'))")"
done
echo "=== STRICT DONE $(date +%T) ==="
