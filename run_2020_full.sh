#!/bin/bash
# ============================================================================
# Full 20:20 (canonical-rebase) experiment queue.
# Regenerates every table/figure in the paper experiment section on the
# 20:20 (40k GRA) base. Sequential on GPU 0-3. Failure-tolerant (continues).
# Waves: 0 cheap evals on existing canonical -> 1 GRPO ablations (GRA base)
#        -> 2 SFT arms (nothink/freecot/sequential/continued) -> 3 72B judges.
# ============================================================================
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
ROOT=/home1/irteam/Qwen2Audio-GRPO; cd "$ROOT"
mkdir -p logs
STATUS="$ROOT/STATUS_2020.md"

RAW="/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
GRA="Tuned/Qwen2-Audio_sft_scale_tag20_tar20"                       # 20:20 merged GRA base
CANON_CK="Tuned/grpo_scale_tag20_tar20/202606171724/checkpoint_0.pth"
UNAV="_DATASETS/UnAV-100/unav100_eval_amr.json"
VAL="_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json"
TUT="_DATASETS/tutse2017/tut2017_eval.json"
PORT=29530

log(){ echo "[$(date '+%m-%d %T')] $*"; echo "- \`$(date '+%m-%d %T')\` $*" >> "$STATUS"; }

# ---- eval helpers -----------------------------------------------------------
evalcore(){  # $1=MERGED $2=CK $3=OUT   -> CM(4shard)+UnAV+TREA+TSQA
  local M="$1" CK="$2" O="$3"; mkdir -p "$O"
  local CKF=""; [ -n "$CK" ] && [ "$CK" != "null" ] && CKF="--ckpt $CK"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
      --model_path "$M" $CKF --output "$O/cm_test_shard${i}.json" --explicit_task > "$O/cm$i.log" 2>&1 &
  done; wait
  CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$M" $CKF --output "$O/unav.json" --explicit_task > "$O/unav.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$M" $CKF --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$M" $CKF --output "$O/tsqa.json" --explicit_task --batch_size 1 > "$O/tsqa.log" 2>&1 &
  wait
}
eval_tecval(){  # $1=MERGED $2=CK $3=OUT
  CUDA_VISIBLE_DEVICES=3 python eval_reasoning_val.py --model_path "$1" --ckpt "$2" --output "$3/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$3/tecval.log" 2>&1
}
ckpt_of(){ ls -t "$1"/*/checkpoint_0.pth 2>/dev/null | head -1; }

run_grpo(){  # $1=cfg(grpo_2020_X) $2=tunedDir
  log "GRPO $1 START"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) \
    grpo_audio.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2")
  if [ -z "$CK" ]; then log "GRPO $1 FAILED (no ckpt)"; return 1; fi
  log "GRPO $1 done ck=$CK ; eval"
  evalcore "$GRA" "$CK" "Eval/$1"
  log "GRPO $1 EVAL done"
}
run_sft(){  # $1=cfg $2=tunedDir $3=mergedOut  -> returns merged base path via echo
  log "SFT $1 START"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=$((PORT++)) \
    train.py --config-name "$1" > "logs/$1.log" 2>&1
  local CK=$(ckpt_of "$2")
  if [ -z "$CK" ]; then log "SFT $1 FAILED (no ckpt)"; return 1; fi
  log "SFT $1 done ck=$CK ; merge -> $3"
  python merge_lora.py --sft-ckpt "$CK" --output "$3" --save-hf > "logs/merge_$1.log" 2>&1
  log "SFT $1 MERGED"
}

# =============================== FREE GPU ===================================
free_gpu(){  # kill ANY of my vLLM (parent+EngineCore+TP workers), poll until GPU0 clear
  pkill -9 -f "VLLM::" 2>/dev/null; pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null)
    [ -n "$u" ] && [ "$u" -lt 2000 ] && return 0
    sleep 10
  done
  log "WARN: GPU0 still busy (${u}MiB) after wait"
}
log "=== 20:20 FULL QUEUE START (rerun) ==="
log "freeing GPU (kill my vLLM workers, poll until clear)"
free_gpu
log "GPU0 used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)MiB"

# =============================== WAVE 0 (cheap, existing canonical) =========
log "WAVE0: TUT on canonical 20:20"
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$TUT" --model_path "$GRA" --ckpt "$CANON_CK" \
  --output Eval/grpo_scale_tag20_tar20/tut.json --explicit_task > Eval/grpo_scale_tag20_tar20/tut.log 2>&1 &
# SFT-20:20 MMAU (GRA arm of mmau table)
CUDA_VISIBLE_DEVICES=1 python eval_mmau_full.py --model_path "$GRA" \
  --output Eval/sft_scale_tag20_tar20/mmau_full --explicit_task > Eval/sft_scale_tag20_tar20_mmau.log 2>&1 &
wait; log "WAVE0: TUT + SFT-MMAU done"
log "WAVE0: CASTELLA full + sliding60 (4 shards)"
for MODE in "" "_sliding60"; do
  EX=""; [ "$MODE" = "_sliding60" ] && EX="--sliding --seg_len 60"
  O="Eval/castella_scale2020${MODE}"; mkdir -p "$O"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python eval_castella.py --model_path "$GRA" --ckpt "$CANON_CK" \
      --output "$O/shard$i.json" $EX --shard $i --num_shards 4 --batch_size 4 > "logs/castella2020${MODE}_$i.log" 2>&1 &
  done; wait
  python eval_castella.py --merge --merge_inputs "$O"/shard{0,1,2,3}.json --merge_output "$O/metrics.json" > "logs/castella2020${MODE}_merge.log" 2>&1
done
log "WAVE0 DONE"

# =============================== WAVE 1 (GRPO ablations, GRA base) ===========
for X in answeronly answerseg beta0p5 beta2p0 beta4p0 joint10k; do
  run_grpo "grpo_2020_$X" "Tuned/grpo_2020_$X" || true
done
log "WAVE1 DONE (reward + beta + Q3 joint)"

# =============================== WAVE 2 (SFT arms) ==========================
# continued-SFT (Q2): SFT on grpo_fair_5k from GRA ckpt -> eval (ckpt null)
if run_sft "sft_2020_continued5k" "Tuned/sft_2020_continued5k" "Tuned/Qwen2-Audio_sft_2020_continued5k"; then
  evalcore "Tuned/Qwen2-Audio_sft_2020_continued5k" null "Eval/sft_2020_continued5k"; log "continued5k EVAL done"
fi
# sequential SFT (Q1): seqA(tag) -> seqB(tar, from seqA ckpt) -> eval seqB
if run_sft "sft_2020_seqA_tag" "Tuned/sft_2020_seqA_tag" "Tuned/Qwen2-Audio_sft_2020_seqA_tag"; then
  SEQA=$(ckpt_of "Tuned/sft_2020_seqA_tag")
  sed -i "s#__SEQA_CKPT__#$SEQA#" configs/sft_2020_seqB_tar.yaml
  log "seqB ckpt set to $SEQA"
  if run_sft "sft_2020_seqB_tar" "Tuned/sft_2020_seqB_tar" "Tuned/Qwen2-Audio_sft_2020_seqB_tar"; then
    evalcore "Tuned/Qwen2-Audio_sft_2020_seqB_tar" null "Eval/sft_2020_sequential"; log "sequential EVAL done"
  fi
fi
# no-think (format arm): SFT -> merge -> GRPO -> eval(+tecval)
if run_sft "sft_2020_nothink" "Tuned/sft_2020_nothink" "Tuned/Qwen2-Audio_sft_2020_nothink"; then
  if run_grpo "grpo_2020_nothink" "Tuned/grpo_2020_nothink"; then
    eval_tecval "Tuned/Qwen2-Audio_sft_2020_nothink" "$(ckpt_of Tuned/grpo_2020_nothink)" "Eval/grpo_2020_nothink"; log "nothink TECval done"
  fi
fi
# free-CoT (format arm)
if run_sft "sft_2020_freecot" "Tuned/sft_2020_freecot" "Tuned/Qwen2-Audio_sft_2020_freecot"; then
  if run_grpo "grpo_2020_freecot" "Tuned/grpo_2020_freecot"; then
    eval_tecval "Tuned/Qwen2-Audio_sft_2020_freecot" "$(ckpt_of Tuned/grpo_2020_freecot)" "Eval/grpo_2020_freecot"; log "freecot TECval done"
  fi
fi
log "WAVE2 DONE (format arms + training-strategy arms)"

# =============================== WAVE 3 (72B consistency judges) ============
log "WAVE3: launching 72B for consistency judges"
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 \
  --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager \
  --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_2020.log 2>&1 &
disown
for i in $(seq 1 50); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
log "72B up; judging TREA-2axis + TECval-2axis for new dirs"
for d in Eval/grpo_2020_*; do
  [ -d "$d/trea" ] && python _scripts/judge_2axis.py --trea_dir "$d/trea" --output "$d/trea/judge_2axis.json" --label "$(basename $d)" > "$d/trea/judge_2axis.log" 2>&1
  [ -d "$d/tecval" ] && python _scripts/judge_2axis_tecval.py --eval_dir "$d/tecval" --output "$d/tecval_2axis.json" --label "$(basename $d)" > "$d/2axis.log" 2>&1
done
log "===== 20:20 FULL QUEUE ALL DONE ====="
