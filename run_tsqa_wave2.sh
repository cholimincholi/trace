#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a

# wave2: 나머지 4개 비율을 GPU 4,5,6,7 에. (wave1 tag10_tar5/10/15/30 은 0-3에서 이미 실행 중)
declare -A GPU=( [tag10_tar50]=4 [tag15_tar10]=5 [tag30_tar10]=6 [tag50_tar10]=7 )

run_one () {
  local cfg=$1 gpu=$2
  local ck=$(ls -t Tuned/sft_sweep_${cfg}/*/checkpoint_0.pth 2>/dev/null | head -1)
  local o=Eval/sft_sweep_${cfg}/tsqa; mkdir -p "$o"
  [ -z "$ck" ] && { echo "[tsqa] NO CKPT $cfg"; return; }
  echo "[tsqa] $cfg gpu$gpu ck=$ck $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu python eval_tsqa.py --model_path "$RAW" --ckpt "$ck" \
    --explicit_task --batch_size 1 --output "$o" > "$o/tsqa.log" 2>&1
}

echo "=== WAVE2 START $(date +%T) ==="
for cfg in "${!GPU[@]}"; do run_one "$cfg" "${GPU[$cfg]}" & done
wait
echo "=== WAVE2 done $(date +%T) ==="

# 8개 전부(0-3 wave1 포함) 끝날 때까지 대기
ALL=(tag10_tar5 tag10_tar10 tag10_tar15 tag10_tar30 tag10_tar50 tag15_tar10 tag30_tar10 tag50_tar10)
echo "=== wait for all 8 summaries $(date +%T) ==="
while :; do
  miss=0
  for c in "${ALL[@]}"; do [ -f Eval/sft_sweep_$c/tsqa/tsqa_summary.json ] || miss=$((miss+1)); done
  [ $miss -eq 0 ] && break
  sleep 20
done

echo ""; echo "######## TSQA SWEEP RESULTS (exact, det) ########"
python3 - <<'PYEOF'
import json, os
cfgs=["tag10_tar5","tag10_tar10","tag10_tar15","tag10_tar30","tag10_tar50","tag15_tar10","tag30_tar10","tag50_tar10"]
print(f"{'ratio':<14}{'overall':>9}{'counting':>10}{'detection':>11}{'no_match':>10}")
for c in cfgs:
    p=f"Eval/sft_sweep_{c}/tsqa/tsqa_summary.json"
    if not os.path.exists(p): print(f"{c:<14}  (missing)"); continue
    s=json.load(open(p)); bt=s.get('by_question_type',{})
    ov=s['overall_acc']*100
    cnt=bt.get('sound counting',{}).get('acc',float('nan'))*100
    det=bt.get('sound detection',{}).get('acc',float('nan'))*100
    print(f"{c:<14}{ov:>9.2f}{cnt:>10.1f}{det:>11.1f}{str(s.get('no_match')):>10}")
PYEOF
echo "=== TSQA SWEEP ALL DONE $(date +%T) ==="
