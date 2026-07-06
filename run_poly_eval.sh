#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CKPT=Tuned/sft_fair_poly_tag10_tar10/202606160145/checkpoint_0.pth
O=Eval/sft_fair_poly_tag10_tar10; mkdir -p $O
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json     --model_path "$RAW" --ckpt "$CKPT" --output $O/cm_test_shard$i.json --explicit_task > $O/cm$i.log 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=0 python eval_trea.py --model_path "$RAW" --ckpt "$CKPT" --output $O/trea --explicit_task > $O/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_mmau_temporal.py --model_path "$RAW" --ckpt "$CKPT" --batch_size 1 --output $O/mmau_ter --explicit_task > $O/mmau_ter.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json --model_path "$RAW" --ckpt "$CKPT" --output $O/tut.json --explicit_task > $O/tut.log 2>&1 &
wait
echo "=== POLY EVAL DONE ==="
