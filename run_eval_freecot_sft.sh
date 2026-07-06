#!/bin/bash
# free-CoT SFT-ONLY eval (no GRPO): CM + UnAV + TREA + TSQA + MMAU. GPU 0,1,2,3.
# raw base + SFT ckpt (same pattern as timeline/no-think SFT evals). Think model.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
CKPT=Tuned/sft_fair_freecot/202606182045/checkpoint_0.pth
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
O=Eval/freecot_sft; mkdir -p "$O"
echo "[freecot SFT eval] start $(date +%T) ckpt=$CKPT"

# CM 4 shards on GPU 0,1,2,3
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
    --model_path "$RAW" --ckpt "$CKPT" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
done
wait; echo "[freecot SFT] CM done $(date +%T)"

# UnAV / TREA / TSQA / MMAU on 0,1,2,3
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$RAW" --ckpt "$CKPT" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$RAW" --ckpt "$CKPT" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$RAW" --ckpt "$CKPT" --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_full.py --model_path "$RAW" --ckpt "$CKPT" --output "$O/mmau_full" --explicit_task > "$O/mmau_full.log" 2>&1 &
wait
echo "===== FREECOT SFT EVAL DONE $(date +%T) ====="
