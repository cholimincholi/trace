#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a

echo "[1] reannotate Fair_TAR_100k (nth fix + target canon) $(date +%T)"
REASONING_BASE=_DATASETS/Fair_TAR_100k python _DATASETS/reannotate_to_mcq_v2.py > logs/redo_reann.log 2>&1
grep -E "subtasks:|succeed" logs/redo_reann.log | head -3
echo "[2] rephrase $(date +%T)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Fair_TAR_100k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Fair_TAR_100k/sft_rephrased.json > logs/redo_rephrase.log 2>&1
echo "[3] nested $(date +%T)"
python _DATASETS/build_fair_nested.py > logs/redo_nested.log 2>&1
grep -E "ratio sweep|to1:|pools" logs/redo_nested.log

echo "[4] SFT sweep GPU 4-7 $(date +%T)"
for cfg in sft_sweep_tag10_tar10 sft_sweep_tag15_tar10 sft_sweep_tag30_tar10 sft_sweep_tag50_tar10; do
  echo "===== SFT $cfg  $(date +%T) ====="
  env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29561 \
    train.py --config-path configs --config-name $cfg
  CKPT=$(ls -t Tuned/${cfg}/*/checkpoint_0.pth 2>/dev/null | head -1)
  [ -z "$CKPT" ] && { echo "[sweep] NO CKPT $cfg"; continue; }
  echo "===== EVAL $cfg  $(date +%T) ====="
  O=Eval/$cfg; mkdir -p $O
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
      --model_path "$RAW" --ckpt "$CKPT" --output $O/cm_test_shard$i.json --explicit_task > $O/cm$i.log 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
    --model_path "$RAW" --ckpt "$CKPT" --output $O/unav.json --explicit_task > $O/unav.log 2>&1 &
  CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
    --model_path "$RAW" --ckpt "$CKPT" --output $O/tut.json --explicit_task > $O/tut.log 2>&1 &
  CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$RAW" --ckpt "$CKPT" --output $O/trea --explicit_task > $O/trea.log 2>&1 &
  CUDA_VISIBLE_DEVICES=7 python eval_mmau_temporal.py --ckpt "$CKPT" --output $O/mmau_ter --explicit_task > $O/mmau_ter.log 2>&1 &
  wait
  echo "===== $cfg DONE $(date +%T) ====="
done
echo "=== REDO SWEEP ALL DONE $(date +%T) ==="
