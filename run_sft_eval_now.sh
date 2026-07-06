#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
SFT_CK=$(ls -t Tuned/sft_count3_tag10_tar10/*/checkpoint_0.pth | head -1)
O=Eval/count3_sft; mkdir -p "$O"
echo "[sft-eval] GPU4-7 시작 $(date +%T)  ckpt=$SFT_CK"

# CM 4 shards -> GPU 4,5,6,7
g=4
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
    --model_path "$RAW" --ckpt "$SFT_CK" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  g=$((g+1))
done
wait
echo "[sft-eval] CM done $(date +%T)"

# TREA(4) + MMAU(5) + TSQA-sft(6) + TSQA-raw(7)
CUDA_VISIBLE_DEVICES=4 python eval_trea.py --model_path "$RAW" --ckpt "$SFT_CK" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_mmau_temporal.py --model_path "$RAW" --ckpt "$SFT_CK" --batch_size 1 --output "$O/mmau_ter" --explicit_task > "$O/mmau_ter.log" 2>&1 &
mkdir -p Eval/count3_tsqa
CUDA_VISIBLE_DEVICES=6 python eval_tsqa.py --model_path "$RAW" --ckpt "$SFT_CK" --explicit_task --output Eval/count3_tsqa/sft > Eval/count3_tsqa/sft.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_tsqa.py --model_path "$RAW" --no_lora --no_think --output Eval/count3_tsqa/raw > Eval/count3_tsqa/raw.log 2>&1 &
wait
echo "=== SFT EVAL (count3) 완료 $(date +%T) ==="

# 요약
python3 - << 'PY'
import json,glob,re
# CM
cm_c=cm_n=0
for f in glob.glob('Eval/count3_sft/cm_test_shard*.json'):
    d=json.load(open(f)); d=d.get('annotation',d) if isinstance(d,dict) else d
    for x in d:
        if 'correct' in x: cm_n+=1; cm_c+=int(x['correct'])
print(f"CM: {100*cm_c/max(cm_n,1):.2f}% ({cm_c}/{cm_n})" if cm_n else "CM: (raw json, 메트릭은 로그 참조)")
PY
echo "--- TREA ---"; grep -aE "TREA|overall|o/c/d|accuracy" Eval/count3_sft/trea.log | tail -5
echo "--- MMAU ---"; grep -aE "MMAU|overall|accuracy|Sound" Eval/count3_sft/mmau_ter.log | tail -5
echo "--- TSQA ---"
for n in raw sft; do
  python3 - "$n" << 'PY'
import json,sys
n=sys.argv[1]
try:
    s=json.load(open(f"Eval/count3_tsqa/{n}/tsqa_summary.json"))
    ov=s.get('overall',s.get('accuracy')); ov=ov*100 if ov and ov<1.5 else ov
    bt=s.get('by_question_type',{}); v=bt.get('sound counting')
    sc=f"{100*v[0]/max(v[1],1):.1f}% ({v[0]}/{v[1]})" if isinstance(v,(list,tuple)) else str(v)
    print(f"{n:4s}: overall {ov:.2f}% | sound counting {sc}")
except Exception as e: print(n,"err",e)
PY
done
