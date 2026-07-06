#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
declare -A M=(
 [tag10_tar5]=sft_sweep_tag10_tar5 [tag10_tar10]=sft_sweep_tag10_tar10 [tag10_tar15]=sft_sweep_tag10_tar15
 [tag10_tar30]=sft_sweep_tag10_tar30 [tag10_tar50]=sft_sweep_tag10_tar50
 [tag15_tar10]=sft_sweep_tag15_tar10 [tag30_tar10]=sft_sweep_tag30_tar10 [tag50_tar10]=sft_sweep_tag50_tar10
)
names=(tag10_tar5 tag10_tar10 tag10_tar15 tag10_tar30 tag10_tar50 tag15_tar10 tag30_tar10 tag50_tar10)
gpu=0
for n in "${names[@]}"; do
  ck=$(ls -t Tuned/${M[$n]}/*/checkpoint_0.pth | head -1)
  CUDA_VISIBLE_DEVICES=$gpu python eval_mmau_temporal.py --ckpt "$ck" --batch_size 1 \
    --output Eval/det_$n --explicit_task > logs/det_$n.log 2>&1 &
  gpu=$(( (gpu+1)%4 ))
  [ $gpu -eq 0 ] && wait   # 4개씩 묶어 대기
done
wait
# raw (no_lora) on GPU 0
CUDA_VISIBLE_DEVICES=0 python eval_mmau_temporal.py --no_lora --batch_size 1 \
  --output Eval/det_raw --explicit_task > logs/det_raw.log 2>&1
echo "=== DET MMAU ALL DONE ==="
