#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
MERGED=Tuned/Qwen2-Audio_sft_scale_tag20_tar20
CK=Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth
OUT=Eval/grpo_scale_tag20_tar20
VAL=_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json

echo "[fill] MMAU + TEC-val start $(date +%T)"
CUDA_VISIBLE_DEVICES=2 python eval_mmau_full.py --model_path "$MERGED" --ckpt "$CK" \
    --output "$OUT/mmau_full" --explicit_task > "$OUT/mmau_full.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_reasoning_val.py --model_path "$MERGED" --ckpt "$CK" \
    --output "$OUT/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$OUT/tecval.log" 2>&1 &
wait; echo "[fill] eval done $(date +%T)"

# 72B already serving on :8002 -> 2-axis judge
python _scripts/judge_2axis_tecval.py --eval_dir "$OUT/tecval" \
    --output "$OUT/tecval_2axis.json" --label "scale2020" > "$OUT/2axis.log" 2>&1
echo "===== [fill] ALL DONE $(date +%T) ====="
