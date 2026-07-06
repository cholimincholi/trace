#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo

echo "[wait] poly generation + reannotate 완료 대기..."
while ! grep -q "POLY PIPELINE DONE" logs/poly_full_build.log 2>/dev/null; do sleep 30; done
echo "[wait] done."

echo "[rephrase] TAR think 캐시 적용"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Poly_TAR_30k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Poly_TAR_30k/sft_rephrased.json > logs/poly_rephrase.log 2>&1

echo "[merge] TAG 30k + TAR 10k(rephrased) → 40k"
python3 - <<'PY'
import json, random
random.seed(42); ROOT='/home1/irteam/Qwen2Audio-GRPO/'
def absp(p): return p if p.startswith('/') else ROOT + p.lstrip('./')
# TAG grounding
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
# TAR rephrased MCQ (think)
tar = json.load(open('_DATASETS/Poly_TAR_30k/sft_rephrased.json'))['annotation']
random.shuffle(tar)
for x in tar: x['path'] = absp(x['path'])
tar = tar[:10000]
joint = tag + tar; random.shuffle(joint)
json.dump({'annotation': joint}, open('_DATASETS/Poly_TAG30_TAR10_40k.json', 'w'), ensure_ascii=False)
print(f"TAG {len(tag)} + TAR {len(tar)} = {len(joint)} -> Poly_TAG30_TAR10_40k.json")
PY

echo "[sft] GPU 4-7 학습 시작"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29548 \
  train.py --config-path configs --config-name sft_poly_tag30_tar10 > nohup_sft_poly_tag30tar10.out 2>&1

CKPT=$(ls -t Tuned/sft_poly_tag30_tar10/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "POLY SFT DONE ckpt=$CKPT"
