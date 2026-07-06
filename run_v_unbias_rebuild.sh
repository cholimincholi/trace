#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
N=_DATASETS/v_unbias_nested

echo "[1] TAR/count audio 재생성 (v3, degenerate 없음)"
rm -rf _DATASETS/v_unbias_TAR_100k _DATASETS/v_unbias_count_pool
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/v_unbias_TAR_100k \
  --n_samples 100000 --clip_filter tar --workers 16 --prefix rsng --seed 42 > logs/regen_tar.log 2>&1 &
COUNTFIX=1 python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/v_unbias_count_pool \
  --n_samples 40000 --clip_filter tar --workers 16 --prefix cf --seed 77 > logs/regen_count.log 2>&1 &
wait
echo "[2] reannotate (distinct 그룹)"
REASONING_BASE=_DATASETS/v_unbias_TAR_100k python _DATASETS/reannotate_to_mcq_v2.py > logs/reann_tar.log 2>&1 &
REASONING_BASE=_DATASETS/v_unbias_count_pool python _DATASETS/reannotate_to_mcq_v2.py > logs/reann_count.log 2>&1 &
wait
echo "[3] rephrase (기존 캐시 재사용)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/v_unbias_TAR_100k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/v_unbias_TAR_100k/sft_rephrased.json > logs/rp_tar.log 2>&1
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/v_unbias_count_pool/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/v_unbias_count_pool/sft_rephrased.json > logs/rp_count.log 2>&1
echo "[4] nested (tar 새 + tag 유지)"
python _DATASETS/build_nested_unbias.py > logs/nested_tar.log 2>&1
python _DATASETS/build_tag_nested.py   > logs/nested_tag.log 2>&1
echo "[5] joint + no-think 묶기"
python3 - <<'PY'
import json,random
random.seed(42); N='_DATASETS/v_unbias_nested'; ROOT='/home1/irteam/Qwen2Audio-GRPO/'
def absp(x):
    p=x.get('path','')
    if p and not p.startswith('/'): x['path']=ROOT+p.lstrip('./')
    return x
# joint (tag + tar) 5쌍
for s in [5,10,15,30,50]:
    tag=[absp(x) for x in json.load(open(f'{N}/tag_{s}k.json'))['annotation']]
    tar=json.load(open(f'{N}/tar_{s}k.json'))['annotation']
    j=tag+tar; random.shuffle(j)
    json.dump({'annotation':j}, open(f'{N}/joint_{s}k.json','w'), ensure_ascii=False)
# no-think nested (tar)
nt={}
for b in ['v_unbias_TAR_100k','v_unbias_count_pool']:
    for x in json.load(open(f'_DATASETS/{b}/sft_mcq_v2_train_nothink.json'))['annotation']: nt[x['recipe_id']]=x
for s in [5,10,15,30,50]:
    think=json.load(open(f'{N}/tar_{s}k.json'))['annotation']
    out=[absp(dict(nt[x['recipe_id']])) for x in think if x['recipe_id'] in nt]
    json.dump({'annotation':out}, open(f'{N}/tar_{s}k_nothink.json','w'), ensure_ascii=False)
# tag30+tar10 joint
tag=[absp(x) for x in json.load(open(f'{N}/tag_30k.json'))['annotation']]
tar=json.load(open(f'{N}/tar_10k.json'))['annotation']
j=tag+tar; random.shuffle(j)
json.dump({'annotation':j}, open(f'{N}/joint_tag30_tar10_40k.json','w'), ensure_ascii=False)
print('joint 5쌍 + nothink 5종 + tag30tar10 done')
PY
echo "PIPELINE DONE"
