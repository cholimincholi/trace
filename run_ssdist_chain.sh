#!/bin/bash
# Full HN lineage chain: wait SFT -> merge LoRA -> GRPO -> eval suite -> 2-axis judge.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
MERGED=Tuned/Qwen2-Audio_sft_ssdist_tag10_tar10
VAL=_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
OUT=Eval/grpo_ssdist; mkdir -p "$OUT"

echo "[chain] wait SFT $(date +%T)"
until grep -q ">>> done sft_ssdist" logs/sft_ssdist_master.log 2>/dev/null; do sleep 60; done
SFT_CK=$(ls -t Tuned/sft_ssdist_tag10_tar10/*/checkpoint_0.pth | head -1)
echo "[chain] SFT done, merge LoRA  ckpt=$SFT_CK  $(date +%T)"
python merge_lora.py --sft-ckpt "$SFT_CK" --output "$MERGED" --save-hf > logs/merge_ssdist.log 2>&1
echo "[chain] merged -> $MERGED  $(date +%T)"

# GRPO on merged base
echo "[chain] GRPO start $(date +%T)"
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29522 \
    grpo_audio.py --config-name grpo_ssdist > logs/grpo_ssdist.log 2>&1
CK=$(ls Tuned/grpo_ssdist/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "[chain] GRPO done, ckpt=$CK  $(date +%T)"

# ---- EVAL suite (GPU 0-3) ----
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$MERGED" --ckpt "$CK" --output "$OUT/cm_test_shard${i}.json" --explicit_task > "$OUT/cm${i}.log" 2>&1 &
done
wait; echo "[chain] CM done $(date +%T)"
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$MERGED" --ckpt "$CK" --output "$OUT/unav.json" --explicit_task > "$OUT/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$MERGED" --ckpt "$CK" --output "$OUT/trea" --explicit_task > "$OUT/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$MERGED" --ckpt "$CK" --output "$OUT/tsqa.json" --explicit_task --batch_size 1 > "$OUT/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_reasoning_val.py --model_path "$MERGED" --ckpt "$CK" --output "$OUT/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$OUT/tecval.log" 2>&1 &
wait; echo "[chain] waveB done $(date +%T)"
CUDA_VISIBLE_DEVICES=0 python eval_mmau_full.py --model_path "$MERGED" --ckpt "$CK" --output "$OUT/mmau_full" --explicit_task > "$OUT/mmau_full.log" 2>&1 &
wait; echo "[chain] MMAU done $(date +%T)"

# ---- 72B 2-axis judge on TEC-val (GPU 0,1) ----
source /opt/conda/etc/profile.d/conda.sh; conda activate tracecal_rl
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve "Qwen/Qwen2.5-72B-Instruct" --tensor-parallel-size 2 \
  --port 8002 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager \
  --served-model-name Qwen2.5-72B-Instruct >> logs/vllm_72b_ssdist.log 2>&1 &
disown
for i in $(seq 1 40); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
conda activate qwen2audio-grpo
python _scripts/judge_2axis_tecval.py --eval_dir "$OUT/tecval" --output "$OUT/tecval_2axis.json" --label "hn" > "$OUT/2axis.log" 2>&1
echo "===== [chain] ALL DONE $(date +%T) ====="
