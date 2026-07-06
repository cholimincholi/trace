#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
run(){ CUDA_VISIBLE_DEVICES=$1 python eval_mmau_full.py --model_path "$2" --ckpt "$3" \
  --explicit_task --output Eval/$4/mmfull > Eval/$4/mmfull.log 2>&1; }
run 0 Tuned/Qwen2-Audio_sft_scale_tag20_tar20 Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth grpo_scale_tag20_tar20 &
run 1 Tuned/Qwen2-Audio_sft_scale_tag30_tar30 Tuned/grpo_scale_tag30_tar30/202606171931/checkpoint_0.pth grpo_scale_tag30_tar30 &
run 2 Tuned/Qwen2-Audio_sft_scale_tag50_tar50 Tuned/grpo_scale_tag50_tar50/202606171845/checkpoint_0.pth grpo_scale_tag50_tar50 &
wait
echo "=== full MMAU (n=990) GRPO-final ==="
for p in grpo_scale_tag20_tar20 grpo_scale_tag30_tar30 grpo_scale_tag50_tar50; do
  python3 -c "import json;s=json.load(open('Eval/$p/mmfull/summary.json'));print('$p: Avg',round(s['overall']['acc']*100,2),'Sound',round(s['sound']['acc']*100,2),'Speech',round(s['speech']['acc']*100,2),'Music',round(s['music']['acc']*100,2))"
done
