"""Recover MMAU no_match cases via 72B: map model response -> a choice, recompute accuracy ceiling."""
import json, asyncio, argparse, re
from openai import AsyncOpenAI
LET="ABCDEFGH"
async def pick(client, model, sem, q, choices, resp):
    cl="\n".join(f"{LET[i]}. {c}" for i,c in enumerate(choices))
    prompt=(f"A model answered a multiple-choice audio question. Map its response to ONE choice.\n\n"
            f"Question: {q}\nChoices:\n{cl}\n\nModel response:\n{resp[:1500]}\n\n"
            f"Which choice does the model's response most clearly correspond to? "
            f"Reply with ONLY the letter ({'/'.join(LET[:len(choices)])}), or NONE if it matches no choice.")
    async with sem:
        try:
            r=await client.chat.completions.create(model=model,messages=[{"role":"user","content":prompt}],
                temperature=0.0,max_tokens=3,timeout=60)
            t=r.choices[0].message.content.strip().upper()
            m=re.search(r"[A-H]",t)
            return LET.index(m.group(0)) if m else None
        except: return None

async def main(a):
    items=json.load(open(a.results))
    client=AsyncOpenAI(base_url=a.base_url,api_key="EMPTY",timeout=120.0)
    sem=asyncio.Semaphore(a.concurrency)
    nm=[r for r in items if r.get('pred_idx',-1)==-1 or r.get('pred_text')=='<no_match>']
    picks=await asyncio.gather(*[pick(client,a.model,sem,r['question'],r['choices'],r.get('response','')) for r in nm])
    recovered=0; recov_correct=0
    from collections import Counter
    catgain=Counter()
    for r,p in zip(nm,picks):
        if p is None: continue
        recovered+=1
        if p==r['correct_idx']:
            recov_correct+=1; catgain[r['category']]+=1
    base_correct=sum(1 for r in items if r.get('correct'))
    n=len(items)
    print(f"=== {a.label} ===")
    print(f"  base: {base_correct}/{n} = {100*base_correct/n:.2f}%  | no_match={len(nm)}")
    print(f"  72B recovered a choice for {recovered}/{len(nm)} no_match; of those CORRECT={recov_correct}")
    print(f"  -> ceiling acc if perfect parse: {base_correct+recov_correct}/{n} = {100*(base_correct+recov_correct)/n:.2f}%  (gain +{100*recov_correct/n:.2f}pp)")
    print(f"  recovered-correct by category: {dict(catgain)}")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',required=True); ap.add_argument('--label',default='m')
    ap.add_argument('--base_url',default='http://localhost:8002/v1'); ap.add_argument('--model',default='Qwen2.5-72B-Instruct')
    ap.add_argument('--concurrency',type=int,default=24)
    asyncio.run(main(ap.parse_args()))
