#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
ck () { ls -t Tuned/$1/*/checkpoint_0.pth 2>/dev/null | head -1; }

run_unav () {  # $1=name $2=base $3=ckpt $4=gpu
  O="Eval/abl_$1"; mkdir -p "$O"
  CUDA_VISIBLE_DEVICES=$4 python eval_amr.py --val_ann "$UNAV" \
    --model_path "$2" --ckpt "$3" --output "$O/unav_real.json" --explicit_task > "$O/unav_real.log" 2>&1
}

# wave1: 4개 동시 (GPU 0-3)
run_unav q1_seqSFT     "$RAW"   "$(ck sft_fair_seqB_tar)"     0 &
run_unav q2_contSFT    "$RAW"   "$(ck sft_fair_continued5k)"  1 &
run_unav q3_jointGRPO  "$JBASE" "$(ck grpo_fair_joint)"       2 &
run_unav q4_answeronly "$JBASE" "$(ck grpo_fair_answeronly)"  3 &
wait
# wave2: 나머지 2개
run_unav q5_answerseg  "$JBASE" "$(ck grpo_fair_answerseg)"   0 &
run_unav canonical     "$JBASE" "Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth" 1 &
wait
echo "===== UNAV FIX DONE $(date +%T) ====="
