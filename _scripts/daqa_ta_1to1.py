"""DAQA T-A overall, 1:1 Hungarian matching (decoded vs GT narrative), consistent with TREA."""
import json, re, asyncio, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,"/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import MATCH_RULE
from openai import AsyncOpenAI
NARR={n['audio_index']:n for n in json.load(open('/home1/irteam/Qwen2Audio-GRPO/_DATASETS/DAQA/daqa-dataset/daqa_test_narratives.json'))['narratives']}
def parse_tl(t):
    m=re.search(r"<think>(.*?)</think>",t or "",re.S); b=m.group(1) if m else (t or "")
    return [(float(a),float(b2),d.strip()) for a,b2,d in re.findall(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)s?\s*:\s*([^\n.]+)",b)]
def gt_tl(g):
    out=[]; t=0.0
    for e in g['events']: out.append((t,t+e['duration'],f"{e['source']} {e['action']}")); t+=e['duration']
    return out
def ov(a0,a1,b0,b1): return max(0,min(a1,b1)-max(a0,b0))/max(b1-b0,1e-6)
P="""Do these two audio-event descriptions refer to the SAME real-world sound source/event?\n{m}\nA: {gt}\nB: {pred}\nReply YES or NO only."""
async def judge(cl,g,p,sem):
    async with sem:
        try:
            r=await cl.chat.completions.create(model="Qwen2.5-72B-Instruct",messages=[{"role":"user","content":P.format(m=MATCH_RULE,gt=g,pred=p)}],temperature=0,max_tokens=4,timeout=60)
            return "YES" in r.choices[0].message.content.strip().upper()[:4]
        except: return None
async def main():
    res=json.load(open('/home1/irteam/Qwen2Audio-GRPO/Eval/daqa_mcq_trace2020.json/daqa_results.json'))
    samp=[]; pairset=set()
    for r in res:
        g=NARR.get(r['id'])
        if not g: continue
        gts=gt_tl(g); ms=parse_tl(r.get('response',''))
        samp.append((gts,ms))
        for (g0,g1,gl) in gts:
            for (m0,m1,md) in ms:
                if ov(m0,m1,g0,g1)>0.5: pairset.add((gl,md))
    cl=AsyncOpenAI(base_url="http://localhost:8002/v1",api_key="EMPTY",timeout=120); sem=asyncio.Semaphore(64)
    pairs=list(pairset); print(f"judging {len(pairs)} pairs...",flush=True)
    v=await asyncio.gather(*[judge(cl,g,p,sem) for g,p in pairs]); jm=dict(zip(pairs,v))
    tot=[0.0,0]
    for (gts,ms) in samp:
        Nhat=len(ms); N=len(gts)
        if N==0: continue
        E=np.zeros((max(Nhat,1),max(N,1)))
        for ii,(m0,m1,md) in enumerate(ms):
            for jj,(g0,g1,gl) in enumerate(gts):
                if ov(m0,m1,g0,g1)>0.5 and jm.get((gl,md)): E[ii,jj]=1
        C=int(E[linear_sum_assignment(-E)].sum()) if Nhat>0 else 0
        tot[0]+=C/max(Nhat,N); tot[1]+=1
    print(f"DAQA TRACE T-A (1:1, decoded vs GT): incon {(1-tot[0]/tot[1])*100:.2f}%  grounding {tot[0]/tot[1]*100:.2f}%  (n={tot[1]})",flush=True)
asyncio.run(main())
