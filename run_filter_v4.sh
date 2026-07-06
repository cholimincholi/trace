#!/bin/bash
# Auto-run after SFT v4 completes: inference + RFT filtering
# Stage 1: 1k samples (Gaussian center=0.35, sigma=0.15)
# Stage 2: 1.5k samples (Gaussian center=0.30, sigma=0.20)
# iters_per_epoch unchanged (stage1=2000, stage2=4000)
set -e

TUNED_DIR="./Tuned/sft_amr_v4_nothink"
CANDIDATE="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v4/sft_v4_30k.json"
MODEL_PATH="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
OUTPUT_DIR="./rft_v4_filtering"

echo "[$(date)] Waiting for checkpoint..."
until find "$TUNED_DIR" -name "checkpoint_best.pth" -o -name "checkpoint_0.pth" 2>/dev/null | grep -q .; do
    sleep 30
done

CKPT=$(find "$TUNED_DIR" \( -name "checkpoint_best.pth" -o -name "checkpoint_0.pth" \) | sort | tail -1)
echo "[$(date)] SFT done. Checkpoint: $CKPT"

mkdir -p "$OUTPUT_DIR/stage1" "$OUTPUT_DIR/stage2"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_DISABLED=true

# ── Stage 1: inference + 1k filtering ────────────────────────────────────────
echo "[$(date)] Stage1: inference + 1k filtering..."
conda run -n qwen2audio-grpo python filter_rft_data.py \
    --candidate  "$CANDIDATE" \
    --ckpt       "$CKPT" \
    --model-path "$MODEL_PATH" \
    --output-dir "$OUTPUT_DIR/stage1" \
    --num-gpus   8 \
    --batch-size 16 \
    --num-samples      1000 \
    --gaussian-center  0.35 \
    --gaussian-sigma   0.15 \
    2>&1 | tee "$OUTPUT_DIR/stage1/filter.log"

# ── Stage 2: reuse cached predictions, 1.5k filtering ────────────────────────
echo "[$(date)] Stage2: 1.5k filtering (cached predictions)..."
conda run -n qwen2audio-grpo python filter_rft_data.py \
    --candidate   "$CANDIDATE" \
    --cached-pred "$OUTPUT_DIR/stage1/predictions.json" \
    --output-dir  "$OUTPUT_DIR/stage2" \
    --num-samples      1500 \
    --gaussian-center  0.30 \
    --gaussian-sigma   0.20 \
    2>&1 | tee "$OUTPUT_DIR/stage2/filter.log"

echo "[$(date)] All done."
echo "  Stage1 (1k):  $OUTPUT_DIR/stage1/"
echo "  Stage2 (1.5k): $OUTPUT_DIR/stage2/"
