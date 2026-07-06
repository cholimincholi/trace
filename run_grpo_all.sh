#!/bin/bash
# run_grpo_all.sh
# Run GRPO training sequentially for each SFT scale (5k, 10k, 15k, 30k)
# Each uses 8 GPUs via torchrun
#
# Usage:
#   bash run_grpo_all.sh

set -e

cd "$(dirname "$0")"

for SIZE in 5k 10k 15k 30k; do
    echo ""
    echo "########################################"
    echo "# GRPO Training: sft_cot_${SIZE}"
    echo "# Config: configs/grpo_config_${SIZE}.yaml"
    echo "# $(date)"
    echo "########################################"
    echo ""

    torchrun --nproc_per_node=8 --master_port=29500 \
        grpo_audio.py --config-name grpo_config_${SIZE}

    echo ""
    echo ">>> Done: GRPO from sft_cot_${SIZE} ($(date))"
    echo ""
done

echo ""
echo "========================================"
echo " All GRPO training complete!"
echo " Checkpoints in ./Tuned/grpo_{5k,10k,15k,30k}/"
echo "========================================"
