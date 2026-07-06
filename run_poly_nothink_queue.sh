#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "[queue] waiting for current 50k SFT to finish..."
while ! grep -q "SFT DONE" nohup_sft_fair_tar10poly10.out 2>/dev/null; do
  pgrep -f "config-name sft_fair_tag30_tar10poly10" >/dev/null || { sleep 5; grep -q "SFT DONE" nohup_sft_fair_tar10poly10.out 2>/dev/null && break; \
    pgrep -f "config-name sft_fair_tag30_tar10poly10" >/dev/null || { echo "[queue] proc gone; proceeding"; break; }; }
  sleep 30
done
echo "[queue] 50k SFT done. launching poly-only no_think SFT on GPU 0-3"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29550 \
  train.py --config-path configs --config-name sft_poly_mmau_10k_nothink
echo "=== POLY NOTHINK SFT DONE ==="
