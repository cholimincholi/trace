#!/bin/bash
# When l10 (lambda=1.0) finishes: eval TEC-val -> 2-axis count judge -> compare
# vs canonical GRPO and l03. Then full benchmark suite. 72B judge already on GPU 4,5.
cd /home1/irteam/Qwen2Audio-GRPO
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
export TORCH_CUDNN_SDPA_ENABLED=0
BASE=Tuned/Qwen2-Audio_sft_sweep_tag10_tar10
VAL=_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json
OUT=Eval/grpo_fair_card_l10; mkdir -p "$OUT"

echo "[l10cmp] waiting for l10 training to finish $(date +%T)"
until grep -q ">>> done l10" logs/grpo_card_l10_master.log 2>/dev/null; do sleep 60; done
CK=$(ls Tuned/grpo_fair_card_l10/*/checkpoint_0.pth 2>/dev/null | head -1)
echo "[l10cmp] l10 done, ckpt=$CK  $(date +%T)"

# --- FAST PATH: TEC-val (GPU 0) -> 2-axis count judge ---
CUDA_VISIBLE_DEVICES=0 python eval_reasoning_val.py --model_path "$BASE" --ckpt "$CK" \
  --output "$OUT/tecval" --val_ann "$VAL" --explicit_task --batch_size 8 > "$OUT/tecval.log" 2>&1
echo "[l10cmp] tecval done $(date +%T)"

# ensure 72B up
for i in $(seq 1 20); do curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q 72B && break; sleep 15; done
python _scripts/judge_2axis_tecval.py --eval_dir "$OUT/tecval" \
  --output "$OUT/tecval_2axis.json" --label "l10 lambda=1.0" > "$OUT/2axis.log" 2>&1
echo "[l10cmp] 2-axis done $(date +%T)"

# --- COMPARISON TABLE (counting audio/reason-incon) ---
python3 - <<'PY' 2>&1 | tee "$OUT/count_compare.txt"
import json
from collections import defaultdict
def incon(path):
    s=json.load(open(path))
    by=defaultdict(lambda:{'T':[0,0],'R':[0,0]})
    for x in s:
        st=x['subtask']
        if x.get('T') is not None: by[st]['T'][1]+=1; by[st]['T'][0]+=int(x['T'])
        if x.get('R') is not None: by[st]['R'][1]+=1; by[st]['R'][0]+=int(x['R'])
    out={}
    for st,d in by.items():
        ai=100*(1-d['T'][0]/d['T'][1]) if d['T'][1] else None
        ri=100*(1-d['R'][0]/d['R'][1]) if d['R'][1] else None
        out[st]=(ai,ri)
    return out
models=[('canonical(no card)','Eval/tecval_2axis/grpo_2axis.json'),
        ('l03 lambda=0.3','Eval/grpo_fair_card_l03/tecval_2axis.json'),
        ('l10 lambda=1.0','Eval/grpo_fair_card_l10/tecval_2axis.json')]
print(f"{'model':<22}{'cnt_inst audio/reason':>26}{'cnt_dist audio/reason':>26}")
for name,p in models:
    try:
        d=incon(p)
        ci=d.get('counting_instance',(None,None)); cd=d.get('counting_distinct',(None,None))
        print(f"{name:<22}{ci[0]:>11.1f} /{ci[1]:>7.1f}   {cd[0]:>11.1f} /{cd[1]:>7.1f}")
    except Exception as e:
        print(f"{name:<22} ERR {e}")
print("\n(audio-incon=T fail / reason-incon=R fail; lower=better)")
PY
echo "[l10cmp] COUNT COMPARE DONE $(date +%T)"

# --- FULL BENCHMARK SUITE (GPU 0-3 now free) ---
UNAV=_DATASETS/UnAV-100/unav100_eval_amr.json
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python eval_amr.py --val_ann _DATASETS/Clotho-Moment/cm_test_shard${i}.json \
    --model_path "$BASE" --ckpt "$CK" --output "$OUT/cm_test_shard${i}.json" --explicit_task > "$OUT/cm${i}.log" 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES=0 python eval_amr.py --val_ann "$UNAV" --model_path "$BASE" --ckpt "$CK" --output "$OUT/unav.json" --explicit_task > "$OUT/unav.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval_trea.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/trea" --explicit_task > "$OUT/trea.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval_tsqa.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/tsqa.json" --explicit_task --batch_size 1 > "$OUT/tsqa.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python eval_mmau_full.py --model_path "$BASE" --ckpt "$CK" --output "$OUT/mmau_full" --explicit_task > "$OUT/mmau_full.log" 2>&1 &
wait
echo "===== [l10cmp] ALL DONE $(date +%T) ====="
