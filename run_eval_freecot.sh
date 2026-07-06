#!/bin/bash
# free-CoT GRPO eval: CM + UnAV + TREA + TSQA + MMAU. GPU 4,5,6 only.
# GRPO ckpt loaded on SFT merged base (feedback_lora_base_eval). Think model -> no --no_think.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

BASE=Tuned/Qwen2-Audio_sft_fair_freecot
CKPT=Tuned/grpo_fair_freecot/202606182109/checkpoint_0.pth
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
O=Eval/freecot; mkdir -p "$O"

echo "[eval freecot] start $(date +%T)  base=$BASE ckpt=$CKPT"

# --- Phase 1: Clotho-Moment, 4 shards across GPU 4,5,6 (wave 3+1) ---
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard0.json" \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/cm_test_shard0.json" --explicit_task > "$O/cm0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard1.json" \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/cm_test_shard1.json" --explicit_task > "$O/cm1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard2.json" \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/cm_test_shard2.json" --explicit_task > "$O/cm2.log" 2>&1 &
wait
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard3.json" \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/cm_test_shard3.json" --explicit_task > "$O/cm3.log" 2>&1 &
wait
echo "[eval freecot] CM done $(date +%T)"

# --- Phase 2a: MMAU(long) + TREA + TSQA on 4,5,6 ---
CUDA_VISIBLE_DEVICES=4 python eval_mmau_full.py \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/mmau_full" --explicit_task > "$O/mmau_full.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_trea.py \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_tsqa.py \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
wait
echo "[eval freecot] MMAU/TREA/TSQA done $(date +%T)"

# --- Phase 2b: UnAV ---
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "$UNAV" \
  --model_path "$BASE" --ckpt "$CKPT" --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
wait
echo "===== FREECOT EVAL DONE $(date +%T) ====="
