#!/bin/bash
# Finish SFT table: no-think SFT (full, clean re-eval) + timeline SFT (MMAU + TSQA).
# GPU 1,3,4,5,6 (GPU 2 busy with freecot SFT TSQA, GPU 0 has other user).
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo

RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
NT=Tuned/sft_fair_nothink/202606170035/checkpoint_0.pth          # no-think SFT
TL=Tuned/sft_sweep_tag10_tar10/202606151743/checkpoint_0.pth      # timeline SFT
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
NO=Eval/nothink_sft_clean; mkdir -p "$NO"
TO=Eval/sft_sweep_tag10_tar10
echo "[sft rest] start $(date +%T)"

# wait for freecot SFT TSQA (GPU2) to finish so all GPUs free
while pgrep -f "run_eval_freecot_sft" >/dev/null; do sleep 20; done
echo "[sft rest] freecot SFT done, go $(date +%T)"

# W1: no-think SFT CM shards 0-3 on GPU 1,3,4,5 (--no_think not needed for grounding)
CUDA_VISIBLE_DEVICES=1 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard0.json --model_path "$RAW" --ckpt "$NT" --output "$NO/cm_test_shard0.json" --explicit_task > "$NO/cm0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard1.json --model_path "$RAW" --ckpt "$NT" --output "$NO/cm_test_shard1.json" --explicit_task > "$NO/cm1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard2.json --model_path "$RAW" --ckpt "$NT" --output "$NO/cm_test_shard2.json" --explicit_task > "$NO/cm2.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard3.json --model_path "$RAW" --ckpt "$NT" --output "$NO/cm_test_shard3.json" --explicit_task > "$NO/cm3.log" 2>&1 &
wait; echo "[sft rest] W1 nothink CM done $(date +%T)"

# W2: no-think SFT UnAV(1) TREA(3,--no_think) TSQA(4,--no_think) MMAU(5,--no_think) + timeline MMAU(6)
CUDA_VISIBLE_DEVICES=1 python eval_amr.py --val_ann "$UNAV" --model_path "$RAW" --ckpt "$NT" --output "$NO/unav.json" --explicit_task > "$NO/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_trea.py --model_path "$RAW" --ckpt "$NT" --output "$NO/trea" --explicit_task --no_think > "$NO/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=4 python eval_tsqa.py --model_path "$RAW" --ckpt "$NT" --output "$NO/tsqa.json" --explicit_task --no_think --batch_size 1 > "$NO/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_mmau_full.py --model_path "$RAW" --ckpt "$NT" --output "$NO/mmau_full" --explicit_task --no_think > "$NO/mmau_full.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_mmau_full.py --model_path "$RAW" --ckpt "$TL" --output "$TO/mmau_full" --explicit_task > "$TO/mmau_full.log" 2>&1 &
wait; echo "[sft rest] W2 done $(date +%T)"

# W3: timeline SFT TSQA re-run (old had 142 no_match) on GPU 1
CUDA_VISIBLE_DEVICES=1 python eval_tsqa.py --model_path "$RAW" --ckpt "$TL" --output "$TO/tsqa_rerun.json" --explicit_task --batch_size 1 > "$TO/tsqa_rerun.log" 2>&1 &
wait
echo "===== SFT REST EVAL DONE $(date +%T) ====="
