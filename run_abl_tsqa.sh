#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
ck () { ls -t Tuned/$1/*/checkpoint_0.pth 2>/dev/null | head -1; }

echo "[wait] TAR-only + no-think 학습 종료 대기 $(date +%T)"
while ! grep -qa "TARONLY DONE" nohup_taronly.out; do sleep 30; done
while ! grep -qa "NOTHINK DONE" nohup_nothink.out; do sleep 30; done
echo "[go] 전 모델 TSQA (batch8) $(date +%T)"

# tsqa(name, base, ckpt, gpu, extra_flags)
tsqa () { mkdir -p Eval/tsqa_abl/$1; CUDA_VISIBLE_DEVICES=$4 python eval_tsqa.py --model_path "$2" $5 \
  ${3:+--ckpt $3} --batch_size 8 --output Eval/tsqa_abl/$1 > Eval/tsqa_abl/$1.log 2>&1; }

# wave1 (8 GPU)
tsqa raw          "$RAW"   ""                       0 "--no_lora --no_think" &
tsqa canonical    "$JBASE" "$(ck grpo_fair_tag10_tar10)"  1 "--explicit_task" &
tsqa jointSFT     "$RAW"   "$(ck sft_sweep_tag10_tar10)"  2 "--explicit_task" &
tsqa q1_seqSFT    "$RAW"   "$(ck sft_fair_seqB_tar)"      3 "--explicit_task" &
tsqa q2_contSFT   "$RAW"   "$(ck sft_fair_continued5k)"   4 "--explicit_task" &
tsqa q3_jointGRPO "$JBASE" "$(ck grpo_fair_joint)"        5 "--explicit_task" &
tsqa q4_answeronly "$JBASE" "$(ck grpo_fair_answeronly)"  6 "--explicit_task" &
tsqa q5_answerseg "$JBASE" "$(ck grpo_fair_answerseg)"    7 "--explicit_task" &
wait
# wave2 (나머지 2)
tsqa taronlySFT   "$RAW"   "$(ck sft_fair_taronly)"       0 "--explicit_task" &
tsqa nothink      "$RAW"   "$(ck sft_fair_nothink)"       1 "--no_think" &
wait
echo "===== ABL TSQA DONE $(date +%T) ====="
PYEOF=$(cat <<'PY'
import json,glob,os
print("\n######## 전 ablation TSQA (batch8) ########")
print(f"{'model':16}{'overall':>9}{'counting':>10}")
for d in sorted(glob.glob('Eval/tsqa_abl/*/tsqa_summary.json')):
    n=d.split('/')[-2]; s=json.load(open(d)); bt=s['by_question_type']
    print(f"{n:16}{s['overall_acc']*100:8.1f}%{bt['sound counting']['acc']*100:9.1f}%")
PY
)
python3 -c "$PYEOF"
