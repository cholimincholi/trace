#!/bin/bash
# Finish the 3-arm table on GPU 4,5,6:
#   (A) no-think arm FULL eval: CM+UnAV+TREA+TSQA+MMAU  (MCQ tasks use --no_think)
#   (B) timeline-think: MMAU-full + TSQA only (CM/TREA/UnAV already on disk)
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

# wait until the free-CoT eval frees GPU 4
echo "[3arm] waiting for free-CoT eval to finish $(date +%T)"
while pgrep -f "run_eval_freecot" >/dev/null; do sleep 20; done
echo "[3arm] go $(date +%T)"

# --- no-think arm ---
NT_BASE=Tuned/Qwen2-Audio_sft_fair_nothink
NT_CK=Tuned/grpo_fair_nothink/202606182306/checkpoint_0.pth
NO=Eval/nothink_fair; mkdir -p "$NO"
# --- timeline arm (only the 2 missing benches) ---
TL_BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
TL_CK=Tuned/grpo_fair_tag10_tar10/202606152234/checkpoint_0.pth
TO=Eval/grpo_fair_tag10_tar10
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json

# Wave 1: no-think CM shard0,1,2
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard0.json --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/cm_test_shard0.json" --explicit_task > "$NO/cm0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard1.json --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/cm_test_shard1.json" --explicit_task > "$NO/cm1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard2.json --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/cm_test_shard2.json" --explicit_task > "$NO/cm2.log" 2>&1 &
wait; echo "[3arm] W1 done $(date +%T)"

# Wave 2: no-think CM shard3 + UnAV + TREA(no_think)
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard3.json --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/cm_test_shard3.json" --explicit_task > "$NO/cm3.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann "$UNAV" --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/unav.json" --explicit_task > "$NO/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/trea" --explicit_task --no_think > "$NO/trea.log" 2>&1 &
wait; echo "[3arm] W2 done $(date +%T)"

# Wave 3: no-think TSQA(no_think) + MMAU(no_think) + timeline MMAU(think)
CUDA_VISIBLE_DEVICES=4 python eval_tsqa.py --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/tsqa.json" --explicit_task --no_think --batch_size 1 > "$NO/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_mmau_full.py --model_path "$NT_BASE" --ckpt "$NT_CK" --output "$NO/mmau_full" --explicit_task --no_think > "$NO/mmau_full.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_mmau_full.py --model_path "$TL_BASE" --ckpt "$TL_CK" --output "$TO/mmau_full" --explicit_task > "$TO/mmau_full.log" 2>&1 &
wait; echo "[3arm] W3 done $(date +%T)"

# Wave 4: timeline TSQA(think)
CUDA_VISIBLE_DEVICES=4 python eval_tsqa.py --model_path "$TL_BASE" --ckpt "$TL_CK" --output "$TO/tsqa.json" --explicit_task --batch_size 1 > "$TO/tsqa.log" 2>&1 &
wait
echo "===== 3ARM FINISH EVAL DONE $(date +%T) ====="
