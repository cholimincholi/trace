#!/bin/bash
set -e
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
GPUS=0,1,6,7
BASE=Tuned/Qwen2-Audio_sft_v3cot_tag10_tar10

note(){ echo "[v3cot-pipe $(date +%H:%M:%S)] $1"; }

# 1) wait SFT ckpt
note "wait SFT v3cot ckpt"
until ls Tuned/sft_v3cot_tag10_tar10/*/checkpoint_0.pth >/dev/null 2>&1; do sleep 60; done
SFT_CK=$(ls -td Tuned/sft_v3cot_tag10_tar10/*/checkpoint_0.pth | head -1)
sleep 30
note "SFT done: $SFT_CK"

# 2) merge
note "merge LoRA -> $BASE"
CUDA_VISIBLE_DEVICES=0 python merge_lora.py --sft-ckpt "$SFT_CK" --output "$BASE" --save-hf > logs/merge_v3cot.log 2>&1
note "merge done"

# 3) GRPO
note "GRPO start (~3h)"
env CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=4 --master_port=29572 \
  grpo_audio.py --config-path configs --config-name grpo_v3cot_tag10_tar10 > logs/grpo_v3cot.log 2>&1
GRPO_CK=$(ls -td Tuned/grpo_v3cot_tag10_tar10/*/checkpoint_0.pth | head -1)
note "GRPO done: $GRPO_CK"

# 4) eval CM/UnAV/TUT/TREA/MMAU/TSQA
note "eval (CM/UnAV/TUT/TREA/MMAU/TSQA)"
bash eval_one.sh "$BASE" "$GRPO_CK" Eval/grpo_v3cot_tag10_tar10 0 1 6 7 > logs/eval_v3cot.log 2>&1
note "eval_one done"

# 5) DAQA 4-shard 고속 (mcq, explicit_task, batch16)
note "DAQA 4-shard"
g=(0 1 6 7)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${g[$i]} python eval_daqa.py --model_path "$BASE" --ckpt "$GRPO_CK" \
    --mcq --explicit_task --batch_size 16 --shard $i --n_shards 4 \
    --output Eval/daqa_v3cot_shard$i > logs/daqa_v3cot_$i.log 2>&1 &
done; wait
python3 - <<'PY'
import json,glob
from collections import Counter,defaultdict
res=[]
for f in sorted(glob.glob('Eval/daqa_v3cot_shard*/daqa_results.json')):
    res+=json.load(open(f))
n=len(res); acc=100*sum(1 for x in res if str(x.get('correct'))=='True')/n
g=defaultdict(list)
for x in res: g[x.get('group')].append(x)
print(f"DAQA v3cot (mcq) n={n} acc={acc:.2f}")
for k,v in sorted(g.items()):
    print(f"  {k}: {100*sum(1 for x in v if str(x.get('correct'))=='True')/len(v):.1f} (n={len(v)})")
json.dump(res,open('Eval/daqa_v3cot_merged.json','w'),ensure_ascii=False)
PY
note "ALL DONE"
