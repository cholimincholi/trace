#!/bin/bash
# Clotho-Moment test evaluation — 3 models on GPU 6, 7
# GPU 6: sft_ans_5k, grpo_5k_full (sequential)
# GPU 7: sft_cot_5k
set -e
cd /home/irteam/Qwen2Audio-GRPO

# Activate conda env
eval "$(conda shell.bash hook)"
conda activate qwen2audio-grpo

GT_FILE="/home/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/test/test.json"

echo "=== Clotho-Moment Evaluation ==="
echo "GPU 6: sft_ans_5k → grpo_5k_full"
echo "GPU 7: sft_cot_5k"
echo ""

# GPU 7: sft_cot_5k
(
  echo "[GPU 7] Starting sft_cot_5k inference..."
  CUDA_VISIBLE_DEVICES=7 python grpo_audio.py \
    --config-path configs/cm_test \
    --config-name cm_test_sft_cot_5k \
    2>&1 | tee eval_results/cm_test/sft_cot_5k_inference.log

  PRED=$(find ./eval_results/cm_test/sft_cot_5k -name "eval_test_epoch_best.json" -type f | head -1)
  echo "[GPU 7] sft_cot_5k metrics... pred=$PRED"
  python convert_and_eval_grpo.py \
    --pred "$PRED" \
    --gt "$GT_FILE" \
    --output-dir eval_results/cm_test/sft_cot_5k \
    2>&1 | tee eval_results/cm_test/sft_cot_5k_metrics.log
  echo "[GPU 7] sft_cot_5k done."
) &

# GPU 6: sft_ans_5k → grpo_5k_full
(
  echo "[GPU 6] Starting sft_ans_5k inference..."
  CUDA_VISIBLE_DEVICES=6 python grpo_audio.py \
    --config-path configs/cm_test \
    --config-name cm_test_sft_ans_5k \
    2>&1 | tee eval_results/cm_test/sft_ans_5k_inference.log

  PRED=$(find ./eval_results/cm_test/sft_ans_5k -name "eval_test_epoch_best.json" -type f | head -1)
  echo "[GPU 6] sft_ans_5k metrics... pred=$PRED"
  python convert_and_eval_grpo.py \
    --pred "$PRED" \
    --gt "$GT_FILE" \
    --output-dir eval_results/cm_test/sft_ans_5k \
    2>&1 | tee eval_results/cm_test/sft_ans_5k_metrics.log
  echo "[GPU 6] sft_ans_5k done. Starting grpo_5k_full inference..."

  CUDA_VISIBLE_DEVICES=6 python grpo_audio.py \
    --config-path configs/cm_test \
    --config-name cm_test_grpo_5k_full \
    2>&1 | tee eval_results/cm_test/grpo_5k_full_inference.log

  PRED=$(find ./eval_results/cm_test/grpo_5k_full -name "eval_test_epoch_best.json" -type f | head -1)
  echo "[GPU 6] grpo_5k_full metrics... pred=$PRED"
  python convert_and_eval_grpo.py \
    --pred "$PRED" \
    --gt "$GT_FILE" \
    --output-dir eval_results/cm_test/grpo_5k_full \
    2>&1 | tee eval_results/cm_test/grpo_5k_full_metrics.log
  echo "[GPU 6] grpo_5k_full done."
) &

wait
echo ""
echo "=== All Clotho-Moment evaluations complete! ==="
echo "Results:"
echo "  eval_results/cm_test/sft_ans_5k/eval_results.json"
echo "  eval_results/cm_test/sft_cot_5k/eval_results.json"
echo "  eval_results/cm_test/grpo_5k_full/eval_results.json"
