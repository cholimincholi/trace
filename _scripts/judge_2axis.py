"""2-axis 72B judge for TREA self-consistency decomposition.
 R-axis: does the model's timeline support the EMITTED answer? (reasoning faithfulness)
 T-axis: does the model's timeline support the CORRECT answer?  (timeline/audio correctness)
Combined with emitted correctness E, classify each sample.
"""
import json, asyncio, sys, argparse
sys.path.insert(0,"/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import extract_think, build_prompt, judge
from openai import AsyncOpenAI

async def main(a):
    client=AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem=asyncio.Semaphore(a.concurrency)
    samples=[]
    for sub in ['order','count','duration']:
        for r in json.load(open(f"{a.trea_dir}/{sub}_results.json")):
            pred=r.get('pred_text',''); tl=extract_think(r.get('response',''))
            gt=str(r.get('correct_text',''))
            if pred=='<no_match>' or not pred or not tl or not gt:
                continue
            samples.append(dict(id=r.get('id'), subtask=sub, question=r.get('question',''),
                                timeline=tl, pred=pred, gt=gt, E=bool(r.get('correct')),
                                response=r.get('response','')))
    # build R and T prompts
    async def jR(s):
        p=build_prompt(s['subtask'], s['question'], s['timeline'], s['pred']); 
        return await judge(client, a.model, p, sem) if p else None
    async def jT(s):
        p=build_prompt(s['subtask'], s['question'], s['timeline'], s['gt']);
        return await judge(client, a.model, p, sem) if p else None
    R=await asyncio.gather(*[jR(s) for s in samples])
    T=await asyncio.gather(*[jT(s) for s in samples])
    for s,r,t in zip(samples,R,T): s['R']=r; s['T']=t
    json.dump(samples, open(a.output,'w'), indent=2, ensure_ascii=False)
    # quick tally
    from collections import Counter
    c=Counter()
    for s in samples:
        if s['R'] is None or s['T'] is None: c['unjudged']+=1; continue
        c[(s['T'],s['R'],s['E'])]+=1
    print(f"=== {a.label} (n_measurable={len(samples)}) ===")
    for k,v in sorted(c.items(), key=lambda x:str(x[0])): print(" ", k, v)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--trea_dir', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='m'); ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct'); ap.add_argument('--concurrency', type=int, default=24)
    asyncio.run(main(ap.parse_args()))
