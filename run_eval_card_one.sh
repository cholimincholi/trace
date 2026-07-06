#!/bin/bash
# Eval ONE cardinality-penalty GRPO model on GPU 4,5,6,7 (timeline think model).
# Usage: bash run_eval_card_one.sh <TAG>   (TAG = l03 | l05 | l10)
# Base = SFT merged (sft_sweep_tag10_tar10), ckpt = grpo_fair_card_<TAG> LoRA.
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
TAG="$1"
BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
CK=$(ls Tuned/grpo_fair_card_${TAG}/*/checkpoint_0.pth 2>/dev/null | head -1)
[ -z "$CK" ] && { echo "[eval $TAG] NO ckpt found"; exit 1; }
OUT=Eval/grpo_fair_card_${TAG}; mkdir -p "$OUT"
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
VAL=_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json
echo "[eval $TAG] start $(date +%T)  ckpt=$CK"

# Wave A: CM 4 shards on GPU 4,5,6,7
for i in 0 1 2 3; do g=$((4+i))
  CUDA_VISIBLE_DEVICES=$g python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$BASE" --ckpt "$CK" --output "$OUT/cm_test_shard${i}.json" --explicit_task > "$OUT/cm${i}.log" 2>&1 &
done
wait; echo "[eval $TAG] CM done $(date +%T)"

# Wave B: UnAV(4) TREA(5) TSQA(6) TEC-val(7)  -- think model, NO --no_think
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann "$UNAV" --model_path "$BASE" --ckpt "$CK" --output "$OUT/unav.json" --explicit_task > "$OUT/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_trea.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/trea" --explicit_task > "$OUT/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_tsqa.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/tsqa.json" --explicit_task --batch_size 1 > "$OUT/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_reasoning_val.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$OUT/tecval.log" 2>&1 &
wait; echo "[eval $TAG] B done $(date +%T)"

# Wave C: MMAU(4)
CUDA_VISIBLE_DEVICES=4 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/mmau_full" --explicit_task > "$OUT/mmau_full.log" 2>&1 &
wait
echo "===== [eval $TAG] ALL DONE $(date +%T) ====="
