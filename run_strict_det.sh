#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CB=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
CK=Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth
mkdir -p Eval/mmfull_strict_raw Eval/mmfull_strict_canonical Eval/tsqa_sd_raw Eval/tsqa_sd_canonical
echo "[strict-det] 시작 $(date +%T)"
# MMAU full strict (det, batch1)
CUDA_VISIBLE_DEVICES=4 python eval_mmau_full.py --model_path "$RAW" --no_lora --no_think --strict_option --batch_size 1 \
  --output Eval/mmfull_strict_raw > Eval/mmfull_strict_raw.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_mmau_full.py --model_path "$CB" --ckpt "$CK" --explicit_task --strict_option --batch_size 1 \
  --output Eval/mmfull_strict_canonical > Eval/mmfull_strict_canonical.log 2>&1 &
# TSQA strict (det, batch1)
CUDA_VISIBLE_DEVICES=6 python eval_tsqa.py --model_path "$RAW" --no_lora --no_think --strict_option --batch_size 1 \
  --output Eval/tsqa_sd_raw > Eval/tsqa_sd_raw.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_tsqa.py --model_path "$CB" --ckpt "$CK" --explicit_task --strict_option --batch_size 1 \
  --output Eval/tsqa_sd_canonical > Eval/tsqa_sd_canonical.log 2>&1 &
wait
echo "=== STRICT-DET DONE $(date +%T) ==="
PY=$(cat <<'PYEOF'
import json
print("\n######## STRICT 결정론 결과 ########")
# MMAU
for n,p in [('raw','Eval/mmfull_strict_raw/summary.json'),('canonical','Eval/mmfull_strict_canonical/summary.json')]:
    s=json.load(open(p)); sc=s['sub_categories']
    print(f"MMAU {n}: Avg {s['overall']['acc']*100:.2f} Sound {s['sound']['acc']*100:.2f} Speech {s['speech']['acc']*100:.2f} Music {s['music']['acc']*100:.2f} | TER {sc['Temporal Event Reasoning']['acc']*100:.1f} Count {sc['Counting']['acc']*100:.1f} | no_match sound {s['sound'].get('no_match')}")
# TSQA
for n,p in [('raw','Eval/tsqa_sd_raw/tsqa_summary.json'),('canonical','Eval/tsqa_sd_canonical/tsqa_summary.json')]:
    s=json.load(open(p)); bt=s['by_question_type']
    print(f"TSQA {n}: overall {s['overall_acc']*100:.2f} | counting {bt['sound counting']['acc']*100:.1f} detection {bt['sound detection']['acc']*100:.1f} | no_match {s.get('no_match')}")
PYEOF
)
python3 -c "$PY"
