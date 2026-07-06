"""72B distinct-source count labeling for crop_safe AudioCaps captions."""
import json, asyncio, re, argparse
from openai import AsyncOpenAI
PROMPT='''Count the number of DISTINCT sound SOURCES in this audio caption.
Rule: synonyms or elaborations of the SAME source = ONE ("clanging and clanking"=1; "dog yipping and barking"=1 dog; "engine revs and accelerates"=1). DIFFERENT objects/agents = separate ("dog barks and people speak"=2). Background ambience counts as a source only if it is a nameable sound.
Caption: "{cap}"
Answer ONLY JSON: {{"n": <int>, "sources": ["..."]}}'''
async def one(client, sem, x):
    async with sem:
        try:
            r=await client.chat.completions.create(model="Qwen2.5-72B-Instruct",
                messages=[{"role":"user","content":PROMPT.format(cap=x["caption"])}],
                temperature=0.0,max_tokens=120)
            t=r.choices[0].message.content
            n=int(re.search(r'"n"\s*:\s*(\d+)',t).group(1))
            s=re.search(r'"sources"\s*:\s*\[([^\]]*)\]',t)
            srcs=[w.strip().strip('"') for w in (s.group(1).split(',') if s else []) if w.strip()]
        except Exception as e:
            n=-1; srcs=[]
        return {"audiocap_id":x["audiocap_id"],"caption":x["caption"],
                "caption_type":x["caption_type"],"n_sources":n,"sources":srcs}
async def main(a):
    d=json.load(open(a.inp)); s=d if isinstance(d,list) else list(d.values())
    if a.limit: s=s[:a.limit]
    client=AsyncOpenAI(base_url="http://localhost:8002/v1",api_key="EMPTY",timeout=90)
    sem=asyncio.Semaphore(a.concurrency)
    res=await asyncio.gather(*[one(client,sem,x) for x in s])
    json.dump(res,open(a.out,"w"),ensure_ascii=False)
    from collections import Counter
    print("done",len(res),"| n_sources dist:",dict(Counter(r["n_sources"] for r in res)))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--inp",default="_DATASETS/AudioCaps/annotation/caption_type/crop_safe.json")
    p.add_argument("--out",default="_DATASETS/AudioCaps/annotation/source_count_crop_safe.json")
    p.add_argument("--concurrency",type=int,default=48); p.add_argument("--limit",type=int,default=0)
    asyncio.run(main(p.parse_args()))
