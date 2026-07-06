#!/bin/bash
# When distmatch GRPO finishes: full bench (GPU 0-3) + TEC-val 2-axis judge,
# then print canonical vs distmatch counting-consistency comparison.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
VAL=_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
OUT=Eval/grpo_fair_distmatch; mkdir -p "$OUT"

echo "[dm] waiting for distmatch training $(date +%T)"
until grep -q ">>> done distmatch" logs/grpo_distmatch_master.log 2>/dev/null; do sleep 60; done
CK=$(ls Tuned/grpo_fair_distmatch/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "[dm] training done, ckpt=$CK $(date +%T)"

# TEC-val (GPU0) + CM 3 shards (GPU1,2,3) wave
CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py --model_path "$BASE" --ckpt "$CK" \
  --output "$OUT/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$OUT/tecval.log" 2>&1 &
for i in 0 1 2; do g=$((1+i))
  CUDA_VISIBLE_DEVICES=$g python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$BASE" --ckpt "$CK" --output "$OUT/cm_test_shard${i}.json" --explicit_task > "$OUT/cm${i}.log" 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard3.json \
  --model_path "$BASE" --ckpt "$CK" --output "$OUT/cm_test_shard3.json" --explicit_task > "$OUT/cm3.log" 2>&1
echo "[dm] tecval+CM done $(date +%T)"

# UnAV(0) TREA(1) TSQA(2) MMAU(3)
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$BASE" --ckpt "$CK" --output "$OUT/unav.json" --explicit_task > "$OUT/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/trea" --explicit_task > "$OUT/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/tsqa.json" --explicit_task --batch_size 1 > "$OUT/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/mmau_full" --explicit_task > "$OUT/mmau_full.log" 2>&1 &
wait
echo "[dm] bench done $(date +%T)"

# relaunch 72B (GPU 0,1 TP=2) for TEC-val 2-axis judge
source /opt/conda/etc/profile.d/conda.sh; conda activate tracecal_rl
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve "Qwen/Qwen2.5-72B-Instruct" \
  --tensor-parallel-size 2 --port 8002 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --enforce-eager --served-model-name Qwen2.5-72B-Instruct \
  >> logs/vllm_72b_distmatch.log 2>&1 &
disown
for i in $(seq 1 40); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
conda activate qwen2audio-grpo
python _scripts/judge_2axis_tecval.py --eval_dir "$OUT/tecval" \
  --output "$OUT/tecval_2axis.json" --label "distmatch" > "$OUT/2axis.log" 2>&1
echo "[dm] 2-axis done $(date +%T)"

# comparison: canonical vs distmatch counting inconsistency
python3 - <<'PY' 2>&1 | tee "$OUT/compare.txt"
import json
from collections import defaultdict
def inc(path):
    s=json.load(open(path)); by=defaultdict(lambda:{'T':[0,0],'R':[0,0]})
    for x in s:
        st=x['subtask']
        if x.get('T') is not None: by[st]['T'][1]+=1; by[st]['T'][0]+=int(x['T'])
        if x.get('R') is not None: by[st]['R'][1]+=1; by[st]['R'][0]+=int(x['R'])
    out={}
    for st,d in by.items():
        out[st]=(100*(1-d['T'][0]/d['T'][1]) if d['T'][1] else None,
                 100*(1-d['R'][0]/d['R'][1]) if d['R'][1] else None)
    return out
M=[('canonical','Eval/tecval_2axis/grpo_2axis.json'),
   ('card l10','Eval/grpo_fair_card_l10/tecval_2axis.json'),
   ('distmatch','Eval/grpo_fair_distmatch/tecval_2axis.json')]
print(f"{'model':<14}{'cnt_inst T/R':>20}{'cnt_dist T/R':>20}{'duration T/R':>20}")
for n,p in M:
    try:
        d=inc(p)
        def f(k): a,b=d.get(k,(None,None)); return f"{a:5.1f}/{b:5.1f}" if a is not None else "  -  "
        print(f"{n:<14}{f('counting_instance'):>20}{f('counting_distinct'):>20}{f('duration'):>20}")
    except Exception as e: print(f"{n:<14} ERR {e}")
print("\n(T=audio-incon R=reason-incon; lower=better)")
PY
echo "===== [dm] ALL DONE $(date +%T) ====="
