#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source /opt/conda/etc/profile.d/conda.sh
conda activate qwen2audio-grpo
export BED_PROB=0.15
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a

echo "[1] FAIR TAG(stratify) + TAR(count-uniform) audio 생성"
rm -rf _DATASETS/Fair_TAG_30k _DATASETS/Fair_TAR_30k
python _DATASETS/build_audiocaps_concat.py --output_dir _DATASETS/Fair_TAG_30k \
  --n_samples 34000 --clip_filter tag --workers 32 --stratify_target > logs/fair_tag_gen.log 2>&1 &
python _DATASETS/build_reasoning_concat.py --output_dir _DATASETS/Fair_TAR_30k \
  --n_samples 34000 --clip_filter tar --workers 32 --prefix rsng --seed 42 > logs/fair_tar_gen.log 2>&1 &
wait

echo "[2] reannotate TAR → MCQ"
REASONING_BASE=_DATASETS/Fair_TAR_30k python _DATASETS/reannotate_to_mcq_v2.py > logs/fair_tar_reann.log 2>&1

echo "[3] rephrase (캐시)"
python _DATASETS/rebuild_joint_with_paraphrase.py \
  --joint _DATASETS/Fair_TAR_30k/sft_mcq_v2_train_think.json \
  --cache _DATASETS/paraphrase_cache_clips.json \
  --output _DATASETS/Fair_TAR_30k/sft_rephrased.json > logs/fair_rephrase.log 2>&1

echo "[4] merge TAG 30k + TAR 10k → 40k"
python3 - <<'PY'
import json, random
random.seed(42); ROOT='/home1/irteam/Qwen2Audio-GRPO/'
def absp(p): return p if p.startswith('/') else ROOT + p.lstrip('./')
a = json.load(open('_DATASETS/Fair_TAG_30k/metadata/train_metadata.json'))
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
tar = json.load(open('_DATASETS/Fair_TAR_30k/sft_rephrased.json'))['annotation']
random.shuffle(tar)
for x in tar: x['path'] = absp(x['path'])
tar = tar[:10000]
joint = tag + tar; random.shuffle(joint)
json.dump({'annotation': joint}, open('_DATASETS/Fair_TAG30_TAR10_40k.json', 'w'), ensure_ascii=False)
print(f"TAG {len(tag)} + TAR {len(tar)} = {len(joint)} -> Fair_TAG30_TAR10_40k.json")
PY

echo "[5] SFT (GPU 4-7)"
env CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29549 \
  train.py --config-path configs --config-name sft_fair_tag30_tar10 > nohup_sft_fair.out 2>&1
CKPT=$(ls -t Tuned/sft_fair_tag30_tar10/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "[5] SFT done ckpt=$CKPT"

echo "[6] eval (CM/UnAV/TUT/TREA/MMAU-TER, GPU 4-7)"
O=Eval/sft_fair_tag30_tar10; mkdir -p $O
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4+i)) python eval_amr.py \
    --val_ann _DATASETS/Clotho-Moment/cm_test_shard$i.json \
    --model_path "$RAW" --ckpt "$CKPT" --output $O/cm_test_shard$i.json --explicit_task \
    > $O/cm_shard$i.log 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=4 python eval_amr.py --val_ann _DATASETS/unav100-subset/unav100-subset_reformatted.json \
  --model_path "$RAW" --ckpt "$CKPT" --output $O/unav.json --explicit_task > $O/unav.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python eval_amr.py --val_ann _DATASETS/tutse2017/tut2017_eval.json \
  --model_path "$RAW" --ckpt "$CKPT" --output $O/tut.json --explicit_task > $O/tut.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python eval_trea.py --model_path "$RAW" --ckpt "$CKPT" --output $O/trea --explicit_task > $O/trea.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python eval_mmau_temporal.py --ckpt "$CKPT" --output $O/mmau_ter --explicit_task > $O/mmau_ter.log 2>&1 &
wait
echo "FAIR PIPELINE DONE"
