#!/bin/bash
# RESUME the 20:20 queue: remaining items only (joint10k + WAVE2 + WAVE3 judges).
# Fixes baked in: 72B via tracecal_rl binary; free_gpu polls; evalcore omits --ckpt for SFT base.
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
ROOT=/home1/irteam/Qwen2Audio-GRPO; cd "$ROOT"; mkdir -p logs
ST="$ROOT/STATUS_2020.md"
VLLM_BIN=/opt/conda/envs/tracecal_rl/bin/vllm
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"
VAL="_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json"
PORT=29560
log(){ echo "[$(date '+%m-%d %T')] RSM $*"; echo "- \`$(date '+%m-%d %T')\` RSM $*" >> "$ST"; }
ckpt_of(){ ls -t "$1"/*/checkpoint_0.pth 2>/dev/null | head -1; }

free_gpu(){
  pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null)
    [ -n "$u" ] && [ "$u" -lt 2000 ] && return 0; sleep 10
  done; log "WARN GPU0 busy ${u}MiB"
}
evalcore(){  # $1=MERGED $2=CK $3=OUT (+optional $4=tecval)
  local M="$1" CK="$2" O="$3"; mkdir -p "$O"
  local CKF=""; [ -n "$CK" ] && [ "$CK" != "null" ] && CKF="--ckpt $CK"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
      --model_path "$M" $CKF --output "$O/cm_test_shard${i}.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$M" $CKF --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$M" $CKF --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$M" $CKF --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
  if [ "$4" = "tecval" ]; then
    CUDA_VISIBLE_DEVICES=3 python eval_reasoning_val.py --model_path "$M" $CKF --output "$O/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$O/tecval.log" 2>&1 &
  fi
  wait
}
run_grpo(){ # $1=cfg $2=tuned $3=base $4=out (+ $5=tecval)
  log "GRPO $1 START"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) grpo_audio.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2"); [ -z "$CK" ] && { log "GRPO $1 FAILED"; return 1; }
  log "GRPO $1 done; eval"; evalcore "$3" "$CK" "$4" "$5"; log "GRPO $1 EVAL done"
}
run_sft(){ # $1=cfg $2=tuned $3=mergedOut
  log "SFT $1 START"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) train.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2"); [ -z "$CK" ] && { log "SFT $1 FAILED"; return 1; }
  log "SFT $1 done; merge -> $3"; python merge_lora.py --sft-ckpt "$CK" --output "$3" --save-hf > "logs/merge_$1.log" 2>&1; log "SFT $1 MERGED"
}

log "===== RESUME START ====="
# wait any leftover evals (e.g. β4 tsqa), then free GPU
for i in $(seq 1 40); do pgrep -f "eval_tsqa|eval_trea|eval_amr|eval_reasoning_val" >/dev/null || break; sleep 20; done
free_gpu; log "GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)MiB"

# 1) Q3 joint10k GRPO (base GRA20)
run_grpo "grpo_2020_joint10k" "Tuned/grpo_2020_joint10k" "$GRA" "Eval/grpo_2020_joint10k" || true

# 2) Q2 continued-SFT
if run_sft "sft_2020_continued5k" "Tuned/sft_2020_continued5k" "Tuned/Qwen2-Audio_sft_2020_continued5k"; then
  evalcore "Tuned/Qwen2-Audio_sft_2020_continued5k" null "Eval/sft_2020_continued5k"; log "continued5k EVAL done"
fi
# 3) Q1 sequential (seqA -> seqB)
if run_sft "sft_2020_seqA_tag" "Tuned/sft_2020_seqA_tag" "Tuned/Qwen2-Audio_sft_2020_seqA_tag"; then
  SEQA=$(ckpt_of "Tuned/sft_2020_seqA_tag"); sed -i "s#__SEQA_CKPT__#$SEQA#" configs/sft_2020_seqB_tar.yaml; log "seqB ckpt=$SEQA"
  if run_sft "sft_2020_seqB_tar" "Tuned/sft_2020_seqB_tar" "Tuned/Qwen2-Audio_sft_2020_seqB_tar"; then
    evalcore "Tuned/Qwen2-Audio_sft_2020_seqB_tar" null "Eval/sft_2020_sequential"; log "sequential EVAL done"
  fi
fi
# 4) format: no-think (SFT->merge->GRPO->eval+tecval)
if run_sft "sft_2020_nothink" "Tuned/sft_2020_nothink" "Tuned/Qwen2-Audio_sft_2020_nothink"; then
  run_grpo "grpo_2020_nothink" "Tuned/grpo_2020_nothink" "Tuned/Qwen2-Audio_sft_2020_nothink" "Eval/grpo_2020_nothink" "tecval" || true
fi
# 5) format: free-CoT
if run_sft "sft_2020_freecot" "Tuned/sft_2020_freecot" "Tuned/Qwen2-Audio_sft_2020_freecot"; then
  run_grpo "grpo_2020_freecot" "Tuned/grpo_2020_freecot" "Tuned/Qwen2-Audio_sft_2020_freecot" "Eval/grpo_2020_freecot" "tecval" || true
fi
log "training waves done"

# 6) WAVE3 judges (72B via tracecal_rl binary)
free_gpu
CUDA_VISIBLE_DEVICES=0,1 nohup $VLLM_BIN serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 \
  --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager \
  --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_resume.log 2>&1 &
disown
for i in $(seq 1 50); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
log "72B up; judging format arms"
for d in Eval/grpo_2020_nothink Eval/grpo_2020_freecot; do
  [ -d "$d/trea" ] && python _scripts/judge_2axis.py --trea_dir "$d/trea" --output "$d/trea/judge_2axis.json" --label "$(basename $d)" > "$d/trea/judge_2axis.log" 2>&1
  [ -d "$d/tecval" ] && python _scripts/judge_2axis_tecval.py --eval_dir "$d/tecval" --output "$d/tecval_2axis.json" --label "$(basename $d)" > "$d/tec2axis.log" 2>&1
done
log "===== RESUME ALL DONE ====="
