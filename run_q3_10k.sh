#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
RAW=/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a
JBASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json

echo "[wait] ABL TSQA 종료 대기 (GPU 확보) $(date +%T)"
while ! grep -qa "ABL TSQA DONE" nohup_abl_tsqa.out; do sleep 60; done
echo "[go] Q3-10k (5k TAG + 5k TAR) GRPO $(date +%T)"
env CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29595 \
  grpo_audio.py --config-path configs --config-name grpo_fair_joint10k
CK=$(ls -t Tuned/grpo_fair_joint10k/*/checkpoint_0.pth | head -1)
echo "[Q3-10k] GRPO done $CK $(date +%T)"

O=Eval/abl_q3_10k; mkdir -p "$O"
echo "[eval] CM/UnAV/TREA/TSQA $(date +%T)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann "_DATASETS/Clotho-Moment/cm_test_shard$i.json" \
    --model_path "$JBASE" --ckpt "$CK" --output "$O/cm_test_shard$i.json" --explicit_task > "$O/cm$i.log" 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$JBASE" --ckpt "$CK" --output "$O/unav_real.json" --explicit_task > "$O/unav_real.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$JBASE" --ckpt "$CK" --output "$O/trea" --explicit_task > "$O/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$JBASE" --ckpt "$CK" --explicit_task --batch_size 8 --output "$O/tsqa" > "$O/tsqa.log" 2>&1 &
wait
echo "===== Q3-10k DONE $(date +%T) ====="
PY=$(cat <<'PYEOF'
import json,glob,numpy as np,os
d='Eval/abl_q3_10k'
iou=[]
for f in glob.glob(d+'/cm_test_shard*.json'):
    j=json.load(open(f))
    for k,v in (j.items() if isinstance(j,dict) else []):
        if isinstance(v,list) and v and isinstance(v[0],dict) and 'iou' in v[0]: iou+=[r['iou'] for r in v]
def gm(f):
    j=json.load(open(f)); i=[]
    for k,v in (j.items() if isinstance(j,dict) else []):
        if isinstance(v,list) and v and isinstance(v[0],dict) and 'iou' in v[0]: i+=[r['iou'] for r in v]
    return 100*np.mean(i)
t=json.load(open(d+'/trea/summary.json'))
s=json.load(open(d+'/tsqa/tsqa_summary.json'))
print(f"Q3-10k: CM {100*np.mean(iou):.1f} | UnAV {gm(d+'/unav_real.json'):.1f} | TREA {t['order']['acc']*100:.1f}/{t['count']['acc']*100:.1f}/{t['duration']['acc']*100:.1f}/{t['overall']['acc']*100:.1f} | TSQA {s['overall_acc']*100:.1f}")
PYEOF
)
python3 -c "$PY"
