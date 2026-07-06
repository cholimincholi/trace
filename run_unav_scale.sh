#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
run(){ CUDA_VISIBLE_DEVICES=$1 python eval_amr.py --val_ann $UNAV --model_path "$2" --ckpt "$3" \
  --output Eval/$4/unav_real.json --explicit_task > Eval/$4/unav_real.log 2>&1; }
run 0 Tuned/Qwen2-Audio_sft_sweep_tag10_tar10 Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth grpo_fair_tag10_tar10 &
run 1 Tuned/Qwen2-Audio_sft_scale_tag20_tar20 Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth grpo_scale_tag20_tar20 &
run 2 Tuned/Qwen2-Audio_sft_scale_tag30_tar30 Tuned/grpo_scale_tag30_tar30/202606171931/checkpoint_0.pth grpo_scale_tag30_tar30 &
run 3 Tuned/Qwen2-Audio_sft_scale_tag50_tar50 Tuned/grpo_scale_tag50_tar50/202606171845/checkpoint_0.pth grpo_scale_tag50_tar50 &
wait
echo "=== UnAV real (n=100) ==="
for p in grpo_fair_tag10_tar10 grpo_scale_tag20_tar20 grpo_scale_tag30_tar30 grpo_scale_tag50_tar50; do
  echo "$p: $(grep -h mIoU Eval/$p/unav_real.log|tail -1) $(grep -h 'R@0.5' Eval/$p/unav_real.log|tail -1)"
done
