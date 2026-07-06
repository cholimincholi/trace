#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export BED_PROB=0.15

echo "[1] Fair TAG 100k (stratify) + TAR 100k (5-way+presence) 오디오 병렬 생성 $(date +%T)"
python _DATASETS/build_audiocaps_concat.py --output_dir _DATASETS/Fair_TAG_100k \
  --n_samples 100000 --clip_filter tag --workers 16 --stratify_target > logs/fair100k_tag.log 2>&1 &
TAGPID=$!
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/Fair_TAR_100k \
  --n_samples 100000 --clip_filter tar --workers 16 --prefix rsng --seed 42 > logs/fair100k_tar.log 2>&1 &
TARPID=$!
wait $TAGPID; echo "[1a] TAG done $(date +%T)"
wait $TARPID; echo "[1b] TAR done $(date +%T)"

echo "[2] reannotate TAR -> MCQ (presence 포함) $(date +%T)"
REASONING_BASE=_DATASETS/Fair_TAR_100k python _DATASETS/reannotate_to_mcq_v2.py > logs/fair100k_reann.log 2>&1

echo "[3] rephrase (cache) $(date +%T)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Fair_TAR_100k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Fair_TAR_100k/sft_rephrased.json > logs/fair100k_rephrase.log 2>&1

echo "=== FAIR 100k BUILD DONE $(date +%T) ==="
