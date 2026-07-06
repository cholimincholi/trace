#!/bin/bash
# run_filter_all.sh
# Run RFT filtering for each SFT checkpoint (5k, 10k, 15k, 30k) in parallel
# Each uses 1 GPU for inference → Gaussian filter → output GRPO dataset
#
# Usage:
#   bash run_filter_all.sh

set -e

cd "$(dirname "$0")"

DATA_DIR="/mnt/storage/avqa/workspace/AudioMR/_DATASET/AudioCapsConcat/grounding"

declare -A CANDIDATES
CANDIDATES[5k]="${DATA_DIR}/cot_sft_grounding_5k.json"
CANDIDATES[10k]="${DATA_DIR}/cot_sft_grounding_10k.json"
CANDIDATES[15k]="${DATA_DIR}/cot_sft_grounding_15k.json"
CANDIDATES[30k]="${DATA_DIR}/cot_sft_grounding_30k.json"

declare -A CKPTS
CKPTS[5k]="./Tuned/sft_cot_5k/202603201848/checkpoint_best.pth"
CKPTS[10k]="./Tuned/sft_cot_10k/202603201907/checkpoint_best.pth"
CKPTS[15k]="./Tuned/sft_cot_15k/202603202120/checkpoint_best.pth"
CKPTS[30k]="./Tuned/sft_cot_30k/202603202213/checkpoint_best.pth"

declare -A GPUS
GPUS[5k]=1
GPUS[10k]=2
GPUS[15k]=3
GPUS[30k]=4

PIDS=()
SIZES=(5k 10k 15k 30k)

for SIZE in "${SIZES[@]}"; do
    GPU=${GPUS[$SIZE]}
    OUTPUT_DIR="./rft_filtering/${SIZE}"
    mkdir -p "${OUTPUT_DIR}"

    echo "[Launch] Filtering sft_cot_${SIZE} on GPU ${GPU} → ${OUTPUT_DIR} (data: ${CANDIDATES[$SIZE]})"

    CUDA_VISIBLE_DEVICES=${GPU} python filter_rft_data.py \
        --candidate "${CANDIDATES[$SIZE]}" \
        --ckpt "${CKPTS[$SIZE]}" \
        --output-dir "${OUTPUT_DIR}" \
        --num-samples 2500 \
        --gaussian-center 0.3 \
        --gaussian-sigma 0.2 \
        > "${OUTPUT_DIR}/filter.log" 2>&1 &

    PIDS+=($!)
done

echo ""
echo "All 4 filtering jobs launched (GPUs 1-4)"
echo "Logs: ./rft_filtering/{5k,10k,15k,30k}/filter.log"
echo "Waiting for all to finish..."
echo ""

FAIL=0
for i in "${!SIZES[@]}"; do
    SIZE=${SIZES[$i]}
    PID=${PIDS[$i]}
    if wait ${PID}; then
        echo "[Done] sft_cot_${SIZE} (GPU ${GPUS[$SIZE]}) - SUCCESS"
    else
        echo "[FAIL] sft_cot_${SIZE} (GPU ${GPUS[$SIZE]}) - check ./rft_filtering/${SIZE}/filter.log"
        FAIL=1
    fi
done

echo ""
echo "========================================"
echo " Filtering complete!"
echo " Filtered datasets in ./rft_filtering/{5k,10k,15k,30k}/"
echo "========================================"

if [ ${FAIL} -eq 1 ]; then
    echo " (some jobs failed - check logs)"
    exit 1
fi
