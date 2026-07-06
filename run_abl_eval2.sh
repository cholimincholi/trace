#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
UNAV=_DATASETS/unav100-subset/unav100-subset_reformatted.json

# $1=name $2=base $3=ckpt $4=gpu_a $5=gpu_b $6=gpu_c $7=gpu_d (4 GPUs)
eval_model () {
  local name=$1 base=$2 ckpt=$3 g0=$4 g1=$5 g2=$6 g3=$7
  local O="Eval/abl_$name"; mkdir -p "$O"
  local gpus=($g0 $g1 $g2 $g3)
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
      --model_path "$base" --ckpt "$ckpt" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=$g0 python eval_amr.py --val_ann "$UNAV" --model_path "$base" --ckpt "$ckpt" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=$g1 python eval_trea.py --model_path "$base" --ckpt "$ckpt" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  wait
}

echo "[wait] 5개 ckpt 완성 대기 $(date +%T)"
ck () { ls -t Tuned/$1/*/checkpoint_0.pth 2>/dev/null | head -1; }
while true; do
  Q1=$(ck sft_fair_seqB_tar); Q2=$(ck sft_fair_continued5k); Q3=$(ck grpo_fair_joint)
  Q4=$(ck grpo_fair_answeronly); Q5=$(ck grpo_fair_answerseg)
  [ -n "$Q1" ] && [ -n "$Q2" ] && [ -n "$Q3" ] && [ -n "$Q4" ] && [ -n "$Q5" ] && break
  sleep 60
done
echo "[go] eval 시작 (8 GPU 병렬) $(date +%T)"
# 페어로 병렬: (Q1 on 0-3, Q4 on 4-7), (Q2 on 0-3, Q5 on 4-7), (Q3 on 0-3)
eval_model q1_seqSFT     "$RAW"   "$Q1" 0 1 2 3 &
eval_model q4_answeronly "$JBASE" "$Q4" 4 5 6 7 &
wait
eval_model q2_contSFT    "$RAW"   "$Q2" 0 1 2 3 &
eval_model q5_answerseg  "$JBASE" "$Q5" 4 5 6 7 &
wait
eval_model q3_jointGRPO  "$JBASE" "$Q3" 0 1 2 3
echo "===== ABLATION EVAL DONE $(date +%T) ====="
