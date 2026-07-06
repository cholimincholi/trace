#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
BASE=Tuned/Qwen2-Audio_sft_scale_tag20_tar20
run(){ CUDA_VISIBLE_DEVICES=$1 python eval_amr.py --val_ann $UNAV --model_path "$BASE" --ckpt "$2" \
  --output Eval/$3/unav_real.json --explicit_task > Eval/$3/unav_real.log 2>&1; }
# wave1 (gpu0,1)
run 0 Tuned/grpo_2020_answeronly/202606210319/checkpoint_0.pth grpo_2020_answeronly &
run 1 Tuned/grpo_2020_beta0p5/202606210806/checkpoint_0.pth grpo_2020_beta0p5 &
wait
# wave2
run 0 Tuned/grpo_2020_beta2p0/202606211013/checkpoint_0.pth grpo_2020_beta2p0 &
run 1 Tuned/grpo_2020_beta4p0/202606211222/checkpoint_0.pth grpo_2020_beta4p0 &
wait
echo "=== real UnAV (β sweep) ==="
for c in grpo_2020_answeronly grpo_2020_beta0p5 grpo_2020_beta2p0 grpo_2020_beta4p0; do
  echo "$c: $(grep -h mIoU Eval/$c/unav_real.log|tail -1)"
done
echo "DONE"
