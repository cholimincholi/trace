#!/bin/bash
cd /home/irteam/Qwen2Audio-GRPO 2>/dev/null || cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
# wait for fresh checkpoint
for i in $(seq 1 120); do
  CKPT=$(ls -t Tuned/sft_poly_all_10k/*/checkpoint_0.pth 2>/dev/null | head -1)
  [ -n "$CKPT" ] && break
  sleep 15
done
echo "CKPT=$CKPT"
# wait until training process gone (ckpt fully written)
while pgrep -f "sft_poly_all_10k" >/dev/null; do sleep 10; done
sleep 5
CUDA_VISIBLE_DEVICES=4 python eval_mmau_temporal.py --ckpt "$CKPT" --explicit_task \
  --output results_polyall_mmau > nohup_polyall_mmau.out 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_trea.py --ckpt "$CKPT" --explicit_task \
  --output results_polyall_trea > nohup_polyall_trea.out 2>&1 &
wait
echo "=== POLY-ALL EVAL DONE ==="
echo "--- MMAU TER ---"; cat results_polyall_mmau/summary.json 2>/dev/null
echo "--- TREA ---"; grep -iE "\] Acc:|Overall" nohup_polyall_trea.out 2>/dev/null | tail -6
