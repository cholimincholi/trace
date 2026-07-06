#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export BED_PROB=0.15 POLY_RATIO=0.3

echo "[1] TAG + TAR poly 오디오 (POLY 0.3) $(date +%T)"
python _DATASETS/build_audiocaps_concat.py --output_dir _DATASETS/Fair_TAG_poly10k \
  --n_samples 12000 --clip_filter tag --workers 16 --stratify_target \
  --mode_ratio single:1,long:1,repeat:1,repeat_long:1 > logs/poly10k_tag.log 2>&1 &
TAGPID=$!
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/Fair_TAR_poly10k \
  --n_samples 12000 --clip_filter tar --workers 16 --prefix rsng --seed 42 > logs/poly10k_tar.log 2>&1 &
TARPID=$!
wait $TAGPID; echo "[1a] TAG done $(date +%T)"
wait $TARPID; echo "[1b] TAR done $(date +%T)"

echo "[2] reannotate TAR $(date +%T)"
REASONING_BASE=_DATASETS/Fair_TAR_poly10k python _DATASETS/reannotate_to_mcq_v2.py > logs/poly10k_reann.log 2>&1
grep -E "subtasks:|succeed" logs/poly10k_reann.log | head -3

echo "[3] rephrase $(date +%T)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Fair_TAR_poly10k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Fair_TAR_poly10k/sft_rephrased.json > logs/poly10k_rephrase.log 2>&1

echo "[4] joint tag10+tar10 (각 10k 추출, poly 비율 보존) $(date +%T)"
python3 - <<'PY'
import json, random
random.seed(42); ROOT='/home1/irteam/Qwen2Audio-GRPO/'
def absp(p): return p if p.startswith('/') else ROOT+p.lstrip('./')
a=json.load(open('_DATASETS/Fair_TAG_poly10k/metadata/train_metadata.json'))
a=a['annotation'] if isinstance(a,dict) else a
ok=[x for x in a if x.get('success')]; random.shuffle(ok)
def conv(x):
    spans=x['target_spans']
    Q=(f"Find ALL moments when '{x['query']}' occurs." if len(spans)>1 else f"Find the moment when '{x['query']}' occurs.")
    ans=", ".join(f"{s:.3f} to {e:.3f}" for s,e in spans)
    return {'recipe_id':x['sample_id'],'task':'grounding','subtask':'amr','is_negative':False,
            'path':absp(x['audio_path']),'total_duration':x['total_duration'],'Q':Q,
            'text':f"<answer>{ans}</answer>",'mode':x.get('mode'),'is_poly':x.get('is_poly')}
tag=[conv(x) for x in ok[:10000]]
tar=json.load(open('_DATASETS/Fair_TAR_poly10k/sft_rephrased.json'))['annotation']
random.shuffle(tar)
for x in tar: x['path']=absp(x['path'])
tar=tar[:10000]
joint=tag+tar; random.shuffle(joint)
json.dump({'annotation':joint}, open('_DATASETS/joint_fair_poly_tag10_tar10.json','w'), ensure_ascii=False)
from collections import Counter
print(f"TAG {len(tag)} (poly {sum(1 for x in tag if x.get('is_poly'))}) + TAR {len(tar)} (poly {sum(1 for x in tar if x.get('is_poly'))}) = {len(joint)}")
PY
echo "=== POLY10K BUILD DONE $(date +%T) ==="
