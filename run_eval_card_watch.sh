#!/bin/bash
# Watcher: as each GRPO card run finishes (0-3), eval it on GPU 4,5,6,7.
# The sweep keeps training the next lambda on 0-3 meanwhile.
cd /home1/irteam/Qwen2Audio-GRPO
MASTER=logs/grpo_card_sweep_master.log
for TAG in l03 l05 l10; do
  echo "[watch] waiting for $TAG to finish $(date +%T)"
  until grep -q ">>> done $TAG" "$MASTER" 2>/dev/null; do sleep 60; done
  echo "[watch] $TAG done -> eval on GPU 4-7 $(date +%T)"
  bash run_eval_card_one.sh "$TAG" > logs/eval_card_${TAG}.log 2>&1
  echo "[watch] eval $TAG complete $(date +%T)"
done
echo "===== ALL CARD EVALS DONE $(date +%T) ====="
