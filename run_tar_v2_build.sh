#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export BED_PROB=0.15
echo "[1] build new TAR (5-way + presence)"
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/Fair_TAR_v2_30k \
  --n_samples 34000 --clip_filter tar --workers 32 --prefix rsng --seed 42
echo "[2] reannotate -> MCQ"
REASONING_BASE=_DATASETS/Fair_TAR_v2_30k python _DATASETS/reannotate_to_mcq_v2.py
echo "[3] rephrase (cache)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Fair_TAR_v2_30k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Fair_TAR_v2_30k/sft_rephrased.json
echo "=== TAR V2 BUILD DONE ==="
