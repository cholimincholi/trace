#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10   # GRPO용 merged joint SFT base
UNAV=_DATASETS/unav100-subset/unav100-subset_reformatted.json

eval_model () {  # $1=name $2=base $3=ckpt
  O="Eval/abl_$1"; mkdir -p "$O"
  echo "[eval] $1 (base=$2 ckpt=$3) $(date +%T)"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
      --model_path "$2" --ckpt "$3" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "$UNAV" --model_path "$2" --ckpt "$3" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=5 python eval_trea.py --model_path "$2" --ckpt "$3" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  wait
}

echo "[wait] Q1/Q2/Q3 학습 종료 대기 $(date +%T)"
while ! grep -qa "Q1/Q2/Q3 TRAIN DONE" nohup_abl_q123.out; do sleep 60; done
echo "[go] ablation eval 시작 $(date +%T)"

Q1B=$(ls -t Tuned/sft_fair_seqB_tar/*/checkpoint_0.pth | head -1)
Q2=$(ls -t Tuned/sft_fair_continued5k/*/checkpoint_0.pth | head -1)
Q3=$(ls -t Tuned/grpo_fair_joint/*/checkpoint_0.pth | head -1)
Q4=$(ls -t Tuned/grpo_fair_answeronly/*/checkpoint_0.pth | head -1)
Q5=$(ls -t Tuned/grpo_fair_answerseg/*/checkpoint_0.pth | head -1)

eval_model q1_seqSFT     "$RAW"   "$Q1B"   # SFT: raw base
eval_model q2_contSFT    "$RAW"   "$Q2"    # SFT: raw base
eval_model q3_jointGRPO  "$JBASE" "$Q3"    # GRPO: merged joint base
eval_model q4_answeronly "$JBASE" "$Q4"
eval_model q5_answerseg  "$JBASE" "$Q5"
echo "===== ABLATION EVAL DONE $(date +%T) ====="
