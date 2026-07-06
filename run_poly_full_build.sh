#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
export BED_PROB=0.5

echo "[1] poly TAG + TAR audio 생성 (CPU, 병렬)"
rm -rf _DATASETS/Poly_TAG_30k _DATASETS/Poly_TAR_30k
python _DATASETS/build_audiocaps_concat.py --output_dir _DATASETS/Poly_TAG_30k \
  --n_samples 34000 --clip_filter tag --workers 32 --seed 42 > logs/poly_tag_gen.log 2>&1 &
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/Poly_TAR_30k \
  --n_samples 34000 --clip_filter tar --workers 32 --prefix rsng --seed 42 > logs/poly_tar_gen.log 2>&1 &
wait

echo "[2] reannotate TAR → MCQ(think)"
REASONING_BASE=_DATASETS/Poly_TAR_30k python _DATASETS/reannotate_to_mcq_v2.py > logs/poly_tar_reann.log 2>&1

echo "[3] TAG grounding conv + merge → TAG30k+TAR30k 60k"
python3 - <<'PY'
import json, random
random.seed(42); ROOT='/home1/irteam/Qwen2Audio-GRPO/'
def absp(p): return p if p.startswith('/') else ROOT + p.lstrip('./')
# --- TAG (grounding) ---
a = json.load(open('_DATASETS/Poly_TAG_30k/metadata/train_metadata.json'))
a = a['annotation'] if isinstance(a, dict) else a
ok = [x for x in a if x.get('success')]; random.shuffle(ok)
def conv(x):
    spans = x['target_spans']
    Q = (f"Find ALL moments when '{x['query']}' occurs." if len(spans) > 1
         else f"Find the moment when '{x['query']}' occurs.")
    ans = ", ".join(f"{s:.3f} to {e:.3f}" for s, e in spans)
    return {'recipe_id': x['sample_id'], 'task': 'grounding', 'subtask': 'amr',
            'is_negative': False, 'path': absp(x['audio_path']),
            'total_duration': x['total_duration'],
            'Q': Q, 'text': f"<answer>{ans}</answer>", 'mode': x.get('mode')}
tag = [conv(x) for x in ok[:30000]]
# --- TAR (reasoning MCQ, think) ---
tar = json.load(open('_DATASETS/Poly_TAR_30k/sft_mcq_v2_train_think.json'))['annotation']
random.shuffle(tar)
for x in tar: x['path'] = absp(x['path'])
tar = tar[:30000]
joint = tag + tar; random.shuffle(joint)
json.dump({'annotation': joint}, open('_DATASETS/Poly_TAG30_TAR30_60k.json', 'w'), ensure_ascii=False)
print(f"TAG {len(tag)} + TAR {len(tar)} = {len(joint)} -> Poly_TAG30_TAR30_60k.json")
PY
echo "POLY PIPELINE DONE"
