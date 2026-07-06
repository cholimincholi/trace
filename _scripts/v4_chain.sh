#!/bin/bash
# Auto chain V4:
#   1) wait V4 SFT done
#   2) merge LoRA
#   3) launch V4 SFT eval (GPU 0-3, waits for those GPUs to be free) IN BACKGROUND
#   4) launch V4 GRPO (GPU 4-7)
#   5) wait V4 GRPO done
#   6) launch V4 GRPO eval (GPU 4-7 after GRPO releases them)
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

LOG=logs/v4_chain.log
SFT_DIR=Tuned/sft_paper_final_rat_v4
MERGED=Tuned/Qwen2-Audio_sft_paper_final_rat_v4
GRPO_DIR=Tuned/grpo_paper_final_rat_v4_jaccard
SFT_EVAL_DIR=Eval/sft_paper_final_rat_v4
GRPO_EVAL_DIR=Eval/grpo_paper_final_rat_v4_jaccard

run_eval_suite() {
    local CKPT="$1"; local MODEL_PATH="$2"; local OUT="$3"; local NAME="$4"; local GPUS_LIST="$5"
    # GPUS_LIST e.g. "0,1,2,3"
    IFS=',' read -r -a G_ARR <<< "$GPUS_LIST"
    mkdir -p "$OUT"
    echo "[$(date +%H:%M:%S)] [$NAME] eval start on GPUs $GPUS_LIST → $OUT" | tee -a $LOG

    # Phase 1: CM 4 shards parallel (one per GPU)
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=${G_ARR[$i]} python eval_amr.py \
            --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_shard$i.json \
            --model_path "$MODEL_PATH" --ckpt "$CKPT" \
            --output $OUT/cm_test_shard$i.json --explicit_task \
            > $OUT/cm_test_shard$i.log 2>&1 &
    done
    wait
    # Phase 2: UnAV / TUT / TREA / MMAU parallel
    CUDA_VISIBLE_DEVICES=${G_ARR[0]} python eval_amr.py \
        --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json \
        --model_path "$MODEL_PATH" --ckpt "$CKPT" \
        --output $OUT/unav.json --explicit_task > $OUT/unav.log 2>&1 &
    CUDA_VISIBLE_DEVICES=${G_ARR[1]} python eval_amr.py \
        --val_ann /home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_eval.json \
        --model_path "$MODEL_PATH" --ckpt "$CKPT" \
        --output $OUT/tut.json --explicit_task > $OUT/tut.log 2>&1 &
    CUDA_VISIBLE_DEVICES=${G_ARR[2]} python eval_trea.py \
        --model_path "$MODEL_PATH" --ckpt "$CKPT" \
        --output $OUT/trea --explicit_task > $OUT/trea.log 2>&1 &
    CUDA_VISIBLE_DEVICES=${G_ARR[3]} python eval_mmau_full.py \
        --model_path "$MODEL_PATH" --ckpt "$CKPT" \
        --output $OUT/mmau_full --explicit_task > $OUT/mmau_full.log 2>&1 &
    wait
    # Phase 3: R-val on first GPU
    CUDA_VISIBLE_DEVICES=${G_ARR[0]} python eval_reasoning_val.py \
        --model_path "$MODEL_PATH" --ckpt "$CKPT" \
        --output $OUT/reasoning_val.json > $OUT/reasoning_val.log 2>&1
    echo "[$(date +%H:%M:%S)] [$NAME] eval done" | tee -a $LOG
}

# ---- 1) Wait V4 SFT
echo "[$(date +%H:%M:%S)] Waiting for V4 SFT to finish..." | tee -a $LOG
while pgrep -f "sft_paper_final_rat_v4" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] V4 SFT finished" | tee -a $LOG

CKPT=$(ls -td $SFT_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then echo "[ERROR] no V4 SFT ckpt" | tee -a $LOG; exit 1; fi
echo "[$(date +%H:%M:%S)] Found SFT ckpt: $CKPT" | tee -a $LOG

# ---- 2) Merge LoRA
echo "[$(date +%H:%M:%S)] Merging V4 LoRA..." | tee -a $LOG
CUDA_VISIBLE_DEVICES=4 python merge_lora.py \
    --sft-ckpt "$CKPT" --output "$MERGED" --save-hf >> $LOG 2>&1
echo "[$(date +%H:%M:%S)] Merge done" | tee -a $LOG

# ---- 3) Launch V4 SFT eval IN BACKGROUND on GPU 0-3
#       Wait for GPU 0-3 to be free (TAG-only ablation done)
echo "[$(date +%H:%M:%S)] Waiting for GPU 0-3 free (TAG-only ablation done)..." | tee -a $LOG
while pgrep -f "sft_ablation_tag_only" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU 0-3 free" | tee -a $LOG

(run_eval_suite "$CKPT" \
    "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a" \
    "$SFT_EVAL_DIR" "V4-SFT" "0,1,2,3" > /dev/null 2>&1) &
SFT_EVAL_PID=$!
echo "[$(date +%H:%M:%S)] V4 SFT eval launched in background (PID $SFT_EVAL_PID)" | tee -a $LOG

# ---- 4) Launch V4 GRPO on GPU 4-7
echo "[$(date +%H:%M:%S)] Launching V4 GRPO on GPU 4-7..." | tee -a $LOG
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29503 \
    grpo_audio.py --config-name grpo_paper_final_rat_v4_jaccard \
    >> logs/grpo_paper_final_rat_v4_jaccard.log 2>&1
echo "[$(date +%H:%M:%S)] V4 GRPO done" | tee -a $LOG

# ---- 5) Wait V4 SFT eval to finish (if still running)
echo "[$(date +%H:%M:%S)] Waiting V4 SFT eval to finish..." | tee -a $LOG
wait $SFT_EVAL_PID
echo "[$(date +%H:%M:%S)] V4 SFT eval done" | tee -a $LOG

# ---- 6) V4 GRPO eval on GPU 4-7
GRPO_CKPT=$(ls -td $GRPO_DIR/*/checkpoint_0.pth 2>/dev/null | head -1)
if [ -z "$GRPO_CKPT" ]; then echo "[ERROR] no V4 GRPO ckpt" | tee -a $LOG; exit 1; fi
echo "[$(date +%H:%M:%S)] V4 GRPO ckpt: $GRPO_CKPT" | tee -a $LOG

run_eval_suite "$GRPO_CKPT" "$MERGED" "$GRPO_EVAL_DIR" "V4-GRPO" "4,5,6,7"

echo "[$(date +%H:%M:%S)] ALL V4 CHAIN DONE" | tee -a $LOG
