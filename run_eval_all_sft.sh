#!/bin/bash
# run_eval_all_sft.sh
# Evaluate all SFT-CoT checkpoints (5k, 10k, 15k, 30k) on UnAV100
# Runs 4 evals in parallel on separate GPUs
#
# Usage:
#   bash run_eval_all_sft.sh

set -e

declare -A CKPTS
CKPTS[5k]="./Tuned/sft_cot_5k/202603201848/checkpoint_best.pth"
CKPTS[10k]="./Tuned/sft_cot_10k/202603201907/checkpoint_best.pth"
CKPTS[15k]="./Tuned/sft_cot_15k/202603202120/checkpoint_best.pth"
CKPTS[30k]="./Tuned/sft_cot_30k/202603202213/checkpoint_best.pth"

# GPU assignment: 5k->GPU1, 10k->GPU2, 15k->GPU3, 30k->GPU4
declare -A GPUS
GPUS[5k]=1
GPUS[10k]=2
GPUS[15k]=3
GPUS[30k]=4

PIDS=()
SIZES=(5k 10k 15k 30k)

for SIZE in "${SIZES[@]}"; do
    GPU=${GPUS[$SIZE]}
    echo "[Launch] sft_cot_${SIZE} on GPU ${GPU}"
    bash run_eval.sh ${GPU} "${CKPTS[$SIZE]}" "sft_cot_${SIZE}" \
        > "./grpo_eval_output/eval_sft_cot_${SIZE}.log" 2>&1 &
    PIDS+=($!)
done

echo ""
echo "All 4 evals launched in parallel (GPUs 1-4)"
echo "Logs: ./grpo_eval_output/eval_sft_cot_{5k,10k,15k,30k}.log"
echo "Waiting for all to finish..."
echo ""

FAIL=0
for i in "${!SIZES[@]}"; do
    SIZE=${SIZES[$i]}
    PID=${PIDS[$i]}
    if wait ${PID}; then
        echo "[Done] sft_cot_${SIZE} (GPU ${GPUS[$SIZE]}) - SUCCESS"
    else
        echo "[FAIL] sft_cot_${SIZE} (GPU ${GPUS[$SIZE]}) - check log"
        FAIL=1
    fi
done

echo ""
echo "========================================"
echo " All evaluations complete!"
echo " Results in ./grpo_eval_output/"
echo "========================================"

if [ ${FAIL} -eq 1 ]; then
    echo " (some jobs failed - check logs)"
    exit 1
fi
