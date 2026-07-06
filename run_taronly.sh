#!/bin/bash
# TAR-only SFT + full eval on free GPUs 0,1,6,7 (jh on 2,3,4,5).
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/taronly.log; M="Tuned/Qwen2-Audio_sft_2020_taronly"; O="Eval/sft_2020_taronly"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"; G="0,1,6,7"; GA=(0 1 6 7)
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }
lg "wait for my eval_daqa/eval_tsqa (GPU0,1) to finish"
while pgrep -f "eval_daqa.py|eval_tsqa.py --model" >/dev/null 2>&1; do sleep 60; done
sleep 15
lg "SFT taronly START (GPU $G)"
CUDA_VISIBLE_DEVICES=$G torchrun --nproc_per_node=4 --master_port=29613 train.py --config-name sft_2020_taronly > logs/sft_2020_taronly.log 2>&1
CKP=$(ls -t Tuned/sft_2020_taronly/*/checkpoint_0.pth 2>/dev/null|head -1)
[ -z "$CKP" ] && { lg "SFT FAILED"; exit 1; }
lg "merge"; python merge_lora.py --sft-ckpt "$CKP" --output "$M" --save-hf > logs/merge_taronly.log 2>&1
mkdir -p "$O"; lg "eval on GPU $G"
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=${GA[$i]} python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json --model_path "$M" --output "$O/cm_test_shard${i}.json" --explicit_task > "$O/cm$i.log" 2>&1 & done; wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$M" --output "$O/unav_real.json" --explicit_task > "$O/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$M" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_tsqa.py --model_path "$M" --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_daqa.py --model_path "$M" --explicit_task --mcq --batch_size 16 --output Eval/daqa_mcq_taronly_sft.json > Eval/daqa_mcq_taronly_sft.log 2>&1 &
wait
lg "===== TAR-only ALL DONE ====="; echo "[$(date '+%m-%d %T')] TARONLY DONE" >> STATUS_2020.md
