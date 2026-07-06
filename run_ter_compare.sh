#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
RAW="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
BASE_V4="/home1/irteam/Qwen2Audio-GRPO/Tuned/Qwen2-Audio_sft_paper_final_rat_v4_mgalaT"
GRPO_CKPT="/home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_paper_final_rat_v4_mgalaT_jaccard/202606101505/checkpoint_0.pth"
POLY_CKPT="/home1/irteam/Qwen2Audio-GRPO/Tuned/sft_poly_mmau_10k/202606132354/checkpoint_0.pth"
O=Eval/ter_compare; mkdir -p $O

CUDA_VISIBLE_DEVICES=5 python eval_mmau_temporal.py --no_lora --explicit_task \
  --output $O/raw > $O/raw.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_mmau_temporal.py --model_path "$BASE_V4" --ckpt "$GRPO_CKPT" --explicit_task \
  --output $O/trace > $O/trace.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_temporal.py --ckpt "$POLY_CKPT" --explicit_task \
  --output $O/poly > $O/poly.log 2>&1 &
wait
echo "=== TER COMPARE DONE ==="
for m in raw trace poly; do
  echo -n "$m: "; cat $O/$m/summary.json 2>/dev/null; echo
done
