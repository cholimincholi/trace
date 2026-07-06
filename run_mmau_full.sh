#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
CANO_BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
CANO_CK=Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth
C3_BASE=Tuned/Qwen2-Audio_sft_count3_tag10_tar10
C3_CK=Tuned/grpo_count3_tag10_tar10/202606161202/checkpoint_0.pth
mkdir -p Eval/mmfull_canonical Eval/mmfull_count3
CUDA_VISIBLE_DEVICES=0 python eval_mmau_full.py --model_path "$CANO_BASE" --ckpt "$CANO_CK" --explicit_task \
  --output Eval/mmfull_canonical > Eval/mmfull_canonical.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_mmau_full.py --model_path "$C3_BASE" --ckpt "$C3_CK" --explicit_task \
  --output Eval/mmfull_count3 > Eval/mmfull_count3.log 2>&1 &
wait
echo "=== MMAU FULL DONE $(date +%T) ==="
