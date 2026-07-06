#!/bin/bash
cd /home1/irteam/Qwen2Audio-GRPO
OUT=Eval/sft_overlap_rephrase_40k_v3
RES=logs/overlap_eval_v3_results.txt
# eval 끝날 때까지 대기
until grep -q "EVAL DONE" logs/overlap_eval_v3.log 2>/dev/null; do sleep 60; done
sleep 10
/opt/conda/envs/qwen2audio-grpo/bin/python - << 'PY' > $RES 2>&1
import json,glob,os
OUT="Eval/sft_overlap_rephrase_40k_v3"
def jload(p):
    try: return json.load(open(p))
    except: return None
# CM aggregate 4 shards
def iou(a,b):
    s=max(a[0],b[0]);e=min(a[1],b[1]);inter=max(0,e-s);uni=(a[1]-a[0])+(b[1]-b[0])-inter
    return inter/uni if uni>0 else 0
ious=[]
for f in sorted(glob.glob(f"{OUT}/cm_test_shard*.json")):
    d=jload(f); 
    if not d: continue
    for r in (d.get('results',d) if isinstance(d,dict) else d):
        gt=r.get('gt');pr=r.get('pred')
        if gt and pr and len(gt)==2 and len(pr)==2: ious.append(iou(gt,pr))
if ious:
    n=len(ious)
    print(f"CM (n={n}): mIoU {100*sum(ious)/n:.2f} | R1@0.5 {100*sum(1 for x in ious if x>=0.5)/n:.2f} | R1@0.7 {100*sum(1 for x in ious if x>=0.7)/n:.2f}")
for nm,f in [('UnAV',f'{OUT}/unav.json'),('TUT',f'{OUT}/tut.json')]:
    d=jload(f); m=d.get('metrics') if d else None
    if m: print(f"{nm}: mIoU {m['mIoU']*100:.2f} | R@0.5 {m['R@0.5']*100:.2f} | R@0.7 {m['R@0.7']*100:.2f}")
t=jload(f'{OUT}/trea/summary.json')
if t: print(f"TREA: order {t['order']['acc']*100:.1f} count {t['count']['acc']*100:.1f} dur {t['duration']['acc']*100:.1f} overall {t['overall']['acc']*100:.2f}")
mm=jload(f'{OUT}/mmau_full/summary.json')
if mm:
    sc=mm['sub_categories']
    print(f"MMAU: overall {mm['overall']['acc']*100:.2f} sound {mm['sound']['acc']*100:.2f} music {mm['music']['acc']*100:.2f} speech {mm['speech']['acc']*100:.2f}")
    print(f"  Sound TER {sc.get('Temporal Event Reasoning',{}).get('acc',0)*100:.1f} | Counting {sc.get('Counting',{}).get('acc',0)*100:.1f}")
PY
echo "REPORT_DONE" >> $RES
