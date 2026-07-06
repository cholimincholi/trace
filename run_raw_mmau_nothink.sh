#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
mkdir -p Eval/mmfull_raw_nothink Eval/mmter_raw_nothink
echo "[raw-mmau-nothink] 시작 $(date +%T)"
CUDA_VISIBLE_DEVICES=2 python eval_mmau_full.py --model_path "$RAW" --no_lora --no_think \
  --output Eval/mmfull_raw_nothink > Eval/mmfull_raw_nothink.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_temporal.py --model_path "$RAW" --no_lora --no_think --batch_size 1 \
  --output Eval/mmter_raw_nothink > Eval/mmter_raw_nothink.log 2>&1 &
wait
echo "=== RAW MMAU NO_THINK DONE $(date +%T) ==="
python3 - << 'PY'
import json
s=json.load(open('Eval/mmfull_raw_nothink/summary.json')); sc=s['sub_categories']
r=json.load(open('Eval/mmfull_raw_nothink/all_results.json'))
th=sum(1 for x in r if '<think>' in (x.get('response') or ''))
print(f"raw no_think FULL: Avg {s['overall']['acc']*100:.2f} Sound {s['sound']['acc']*100:.2f} Speech {s['speech']['acc']*100:.2f} Music {s['music']['acc']*100:.2f}")
print(f"  TER {sc['Temporal Event Reasoning']['acc']*100:.2f} Counting {sc['Counting']['acc']*100:.2f} | <think>잔존 {th}/{len(r)} | no_match sound {s['sound'].get('no_match')}")
t=json.load(open('Eval/mmter_raw_nothink/summary.json'))
print(f"raw no_think TER(standalone batch1): {t['acc']*100:.2f}% ({int(t['acc']*t['n'])}/{t['n']}) no_match {t.get('no_match')}")
PY
