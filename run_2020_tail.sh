#!/bin/bash
# Remaining stages after recount: no-think + free-CoT + WAVE3 judges.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
ROOT=/home1/irteam/Qwen2Audio-GRPO; cd "$ROOT"; mkdir -p logs
ST="$ROOT/STATUS_2020.md"; VLLM_BIN=/opt/conda/envs/tracecal_rl/bin/vllm
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"; UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"
VAL="_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json"; PORT=29580
log(){ echo "[$(date '+%m-%d %T')] TAIL $*"; echo "- \`$(date '+%m-%d %T')\` TAIL $*" >> "$ST"; }
ckpt_of(){ ls -t "$1"/*/checkpoint_0.pth 2>/dev/null | head -1; }
free_gpu(){ pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null); [ -n "$u" ] && [ "$u" -lt 2000 ] && return 0; sleep 10; done; }
evalcore(){ local M="$1" CK="$2" O="$3"; mkdir -p "$O"; local CKF=""; [ -n "$CK" ] && [ "$CK" != "null" ] && CKF="--ckpt $CK"
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json --model_path "$M" $CKF --output "$O/cm_test_shard${i}.json" --explicit_task > "$O/cm$i.log" 2>&1 & done; wait
  CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$M" $CKF --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$M" $CKF --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$M" $CKF --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=3 python eval_reasoning_val.py --model_path "$M" $CKF --output "$O/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$O/tecval.log" 2>&1 &
  wait; }
run_sft(){ log "SFT $1 START"; CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) train.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2"); [ -z "$CK" ] && { log "SFT $1 FAILED"; return 1; }; log "SFT $1 done; merge"; python merge_lora.py --sft-ckpt "$CK" --output "$3" --save-hf > "logs/merge_$1.log" 2>&1; log "SFT $1 MERGED"; }
run_grpo(){ log "GRPO $1 START"; CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) grpo_audio.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2"); [ -z "$CK" ] && { log "GRPO $1 FAILED"; return 1; }; log "GRPO $1 done; eval"; evalcore "$3" "$CK" "$4"; log "GRPO $1 EVAL done"; }

log "===== TAIL START (no-think + free-CoT + judges) ====="
free_gpu
# reward ablation: no-Jaccard timeline reward (tIoU only) on GRA20 base
run_grpo "grpo_2020_nojaccard" "Tuned/grpo_2020_nojaccard" "$GRA" "Eval/grpo_2020_nojaccard" || true
if run_sft "sft_2020_nothink" "Tuned/sft_2020_nothink" "Tuned/Qwen2-Audio_sft_2020_nothink"; then
  run_grpo "grpo_2020_nothink" "Tuned/grpo_2020_nothink" "Tuned/Qwen2-Audio_sft_2020_nothink" "Eval/grpo_2020_nothink" || true; fi
if run_sft "sft_2020_freecot" "Tuned/sft_2020_freecot" "Tuned/Qwen2-Audio_sft_2020_freecot"; then
  run_grpo "grpo_2020_freecot" "Tuned/grpo_2020_freecot" "Tuned/Qwen2-Audio_sft_2020_freecot" "Eval/grpo_2020_freecot" || true; fi
log "TAIL training done; WAVE3 judges"
free_gpu
CUDA_VISIBLE_DEVICES=0,1 nohup $VLLM_BIN serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_tail.log 2>&1 &
disown
for i in $(seq 1 50); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
for d in Eval/grpo_2020_nothink Eval/grpo_2020_freecot; do
  [ -d "$d/trea" ] && python _scripts/judge_2axis.py --trea_dir "$d/trea" --output "$d/trea/judge_2axis.json" --label "$(basename $d)" > "$d/trea/judge_2axis.log" 2>&1
  [ -d "$d/tecval" ] && python _scripts/judge_2axis_tecval.py --eval_dir "$d/tecval" --output "$d/tecval_2axis.json" --label "$(basename $d)" > "$d/tec2axis.log" 2>&1
done
log "===== TAIL ALL DONE ====="
