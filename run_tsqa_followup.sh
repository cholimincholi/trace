#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
GR_BASE=Tuned/Qwen2-Audio_sft_count3_tag10_tar10

echo "[tsqa-wait] count3 파이프라인 ALL DONE 대기 $(date +%T)"
while ! grep -qa "COUNT3 PIPELINE ALL DONE" nohup_count3.out; do sleep 60; done
echo "[tsqa] 시작 $(date +%T)"

SFT_CK=$(ls -t Tuned/sft_count3_tag10_tar10/*/checkpoint_0.pth | head -1)
GR_CK=$(ls -t Tuned/grpo_count3_tag10_tar10/*/checkpoint_0.pth | head -1)
echo "SFT_CK=$SFT_CK"; echo "GR_CK=$GR_CK"
mkdir -p Eval/count3_tsqa

# raw baseline (no_think, no ckpt)  -> GPU0
CUDA_VISIBLE_DEVICES=0 python eval_tsqa.py --model_path "$RAW" --no_lora --no_think \
  --output Eval/count3_tsqa/raw > Eval/count3_tsqa/raw.log 2>&1 &
# count3 SFT (raw base + sft ckpt, think)  -> GPU1
CUDA_VISIBLE_DEVICES=1 python eval_tsqa.py --model_path "$RAW" --ckpt "$SFT_CK" --explicit_task \
  --output Eval/count3_tsqa/sft > Eval/count3_tsqa/sft.log 2>&1 &
# count3 GRPO (merged SFT base + grpo ckpt, think)  -> GPU2
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$GR_BASE" --ckpt "$GR_CK" --explicit_task \
  --output Eval/count3_tsqa/grpo > Eval/count3_tsqa/grpo.log 2>&1 &
wait

echo "=== TSQA 요약 (overall / sound counting) $(date +%T) ==="
for n in raw sft grpo; do
  python3 - "$n" << 'PY'
import json,sys
n=sys.argv[1]
s=json.load(open(f"Eval/count3_tsqa/{n}/tsqa_summary.json"))
ov=s.get('overall',s.get('accuracy'))
ov=ov*100 if ov and ov<1.5 else ov
bt=s.get('by_question_type',{})
def fmt(k):
    v=bt.get(k);
    return f"{100*v[0]/max(v[1],1):.1f}% ({v[0]}/{v[1]})" if isinstance(v,(list,tuple)) else str(v)
print(f"{n:5s} overall {ov:.2f}% | sound counting {fmt('sound counting')}")
PY
done
echo "=== TSQA FOLLOWUP DONE $(date +%T) ==="
