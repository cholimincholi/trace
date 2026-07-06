#!/bin/bash
# Flat 8-GPU pool: all DAQA + GRA-base eval + seqA TSQA jobs, 8 in parallel.
# DAQA (slow) listed first so they start immediately; GRA evals fill remaining slots.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/daqa_all.log
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"
GO="Eval/sft_scale_tag20_tar20"; mkdir -p "$GO"
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }

# each JOB is a full command string WITHOUT CUDA_VISIBLE_DEVICES (added per slot)
JOBS=(
# --- DAQA (slow, first) ---
"python eval_daqa.py --model_path $GRA --ckpt Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth --explicit_task --output Eval/daqa_trace2020.json > Eval/daqa_trace2020.log 2>&1"
"python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_2020_nothink --ckpt Tuned/grpo_2020_nothink/202606212343/checkpoint_0.pth --explicit_task --output Eval/daqa_nothink.json > Eval/daqa_nothink.log 2>&1"
"python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_2020_freecot --ckpt Tuned/grpo_2020_freecot/202606220135/checkpoint_0.pth --explicit_task --output Eval/daqa_freecot.json > Eval/daqa_freecot.log 2>&1"
"python eval_daqa.py --model_path $GRA --ckpt Tuned/grpo_2020_answeronly/202606210319/checkpoint_0.pth --explicit_task --output Eval/daqa_answeronly.json > Eval/daqa_answeronly.log 2>&1"
"python eval_daqa.py --model_path $GRA --ckpt Tuned/grpo_2020_nojaccard/202606212048/checkpoint_0.pth --explicit_task --output Eval/daqa_nojaccard.json > Eval/daqa_nojaccard.log 2>&1"
"python eval_daqa.py --model_path $GRA --ckpt Tuned/grpo_2020_joint10k/202606211428/checkpoint_0.pth --explicit_task --output Eval/daqa_joint10k.json > Eval/daqa_joint10k.log 2>&1"
"python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_2020_seqB_tar --explicit_task --output Eval/daqa_sequential.json > Eval/daqa_sequential.log 2>&1"
"python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_2020_continued5k --explicit_task --output Eval/daqa_continued5k.json > Eval/daqa_continued5k.log 2>&1"
"python eval_daqa.py --model_path Tuned/Qwen2-Audio_sft_2020_seqA_tag --explicit_task --output Eval/daqa_tagonly.json > Eval/daqa_tagonly.log 2>&1"
"python eval_daqa.py --model_path $GRA --explicit_task --output Eval/daqa_gra_sft.json > Eval/daqa_gra_sft.log 2>&1"
# --- GRA base full eval + seqA TSQA (faster) ---
"python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard0.json --model_path $GRA --output $GO/cm_test_shard0.json --explicit_task > $GO/cm0.log 2>&1"
"python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard1.json --model_path $GRA --output $GO/cm_test_shard1.json --explicit_task > $GO/cm1.log 2>&1"
"python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard2.json --model_path $GRA --output $GO/cm_test_shard2.json --explicit_task > $GO/cm2.log 2>&1"
"python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard3.json --model_path $GRA --output $GO/cm_test_shard3.json --explicit_task > $GO/cm3.log 2>&1"
"python eval_amr.py --val_ann $UNAV --model_path $GRA --output $GO/unav_real.json --explicit_task > $GO/unav.log 2>&1"
"python eval_trea.py --model_path $GRA --output $GO/trea --explicit_task > $GO/trea.log 2>&1"
"python eval_tsqa.py --model_path $GRA --output $GO/tsqa.json --explicit_task --batch_size 1 > $GO/tsqa.log 2>&1"
"python eval_tsqa.py --model_path Tuned/Qwen2-Audio_sft_2020_seqA_tag --output Eval/sft_2020_seqA_tag/tsqa.json --explicit_task --batch_size 1 > Eval/sft_2020_seqA_tag/tsqa.log 2>&1"
)

lg "===== START flat 8-GPU, ${#JOBS[@]} jobs ====="
i=0
for cmd in "${JOBS[@]}"; do
  gpu=$((i%8))
  lg "slot GPU$gpu: ${cmd:10:60}"
  CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" &
  i=$((i+1))
  [ $((i%8)) -eq 0 ] && wait
done
wait
lg "===== ALL DONE ====="
echo "[$(date '+%m-%d %T')] DAQAALL DONE" >> STATUS_2020.md
