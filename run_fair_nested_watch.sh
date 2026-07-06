#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
echo "[watch] waiting for FAIR 100k BUILD DONE..."
while ! grep -q "FAIR 100k BUILD DONE" nohup_fair_100k.out 2>/dev/null; do
  # abort if the build process died without finishing
  if ! pgrep -f "run_fair_100k.sh" >/dev/null && ! grep -q "FAIR 100k BUILD DONE" nohup_fair_100k.out 2>/dev/null; then
    echo "[watch] build process gone without DONE marker; checking outputs..."
    [ -f _DATASETS/Fair_TAR_100k/sft_rephrased.json ] || { echo "[watch] TAR rephrased missing, abort"; exit 1; }
    break
  fi
  sleep 60
done
echo "[watch] build done. building nested..."
python _DATASETS/build_fair_nested.py
echo "=== FAIR NESTED DONE ==="
