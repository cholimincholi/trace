"""Corrected count timeline-audio (T-axis) re-judge.
Old count-T judge conflated #segments with #distinct-types -> falsely marked
correct-but-multi-segment timelines (e.g. two 'beeping' segments, GT=1) as T=0.
Here: strip the model's own count sentence, force explicit distinct-TYPE enumeration
with repeat-merging, 3-vote majority. T=1 iff judged distinct-type count == GT.
"""
import json, re, asyncio, argparse
from collections import Counter
from openai import AsyncOpenAI

def extract_think(resp):
    m = re.search(r'<think>(.*?)</think>', resp, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r'<think>(.*)', resp, re.DOTALL)
    return m.group(1).strip() if m else ""
RAT = re.compile(r'(?:(?<=\.)\s+|^)((?:The|This)\s+(?:first|second|third|fourth|fifth|last|\w+(?:st|nd|rd|th))\s+(?:segment|event|sound)'
    r'|(?:The|This)\s+segment\s+(?:after|before|that|with)|(?:The|This)\s+event\s+(?:after|before|that)'
    r'|(?:Looking at|On|Comparing|Based on|According to)\b|The\s+timeline\s+shows'
    r'|There\s+(?:are|is)\s+\d|The\s+(?:longest|shortest)(?:-duration)?)', re.I)
SEG = re.compile(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)', re.DOTALL)
def seg_lines(th):
    m = RAT.search(th); seg_text = th[:m.start()] if m else th
    segs = [(float(a),float(b),c.strip().rstrip('.').strip()) for a,b,c in SEG.findall(seg_text)]
    return "\n".join(f"  segment {i+1}: {l}" for i,(_,_,l) in enumerate(segs)), len(segs)

PROMPT = """Count how many DISTINCT sound TYPES appear in this list of audio timeline segments.

{lines}

Rules (critical):
- The same sound appearing in multiple segments is ONE type. Example: two segments both "beeping" = 1 type; three "person snoring" segments = 1 type.
- Synonyms or rephrasings of the same source = ONE type ("car horn" / "horn honking" = 1).
- If one segment lists multiple different sounds (e.g. "a bird chirps and fireworks explode"), each different sound is its own type.

First mentally list the distinct types after merging repeats, then give the count.
Question: is the number of distinct sound types exactly {gt}?
Reply with ONE word: YES or NO."""

async def vote(client, model, prompt, sem, k=3):
    async with sem:
        ys=0; tot=0
        for _ in range(k):
            try:
                r = await client.chat.completions.create(model=model,
                    messages=[{"role":"user","content":prompt}], temperature=0.6, max_tokens=4, timeout=60)
                raw = r.choices[0].message.content.strip().upper(); tot+=1
                if raw.startswith('YES'): ys+=1
            except Exception: pass
        if tot==0: return None
        return ys*2 > tot   # majority YES

async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    rows = json.load(open(f"{a.trea_dir}/count_results.json"))
    samples=[]
    for r in rows:
        pred=r.get('pred_text','')
        if pred=='<no_match>' or not pred: continue
        th=extract_think(r.get('response',''))
        lines,nseg = seg_lines(th)
        if nseg==0: continue
        gt=str(r.get('correct_text',''))
        # only distinct-type count questions (skip instance-count); detect by question
        q=r.get('question','')
        samples.append(dict(id=r.get('id'), gt=gt, q=q, lines=lines, nseg=nseg,
                            E=bool(r.get('correct'))))
    res = await asyncio.gather(*[vote(client, a.model, PROMPT.format(lines=s['lines'], gt=s['gt']), sem) for s in samples])
    for s,t in zip(samples,res): s['T_new']=t
    json.dump(samples, open(a.output,'w'), indent=2, ensure_ascii=False)
    meas=[s for s in samples if s['T_new'] is not None]
    t0=sum(1 for s in meas if s['T_new'] is False)
    print(f"=== {a.label} count-T (corrected, 3-vote) ===")
    print(f"  measurable={len(meas)}  T=0(audio incon)={t0}  rate={100*t0/len(meas):.1f}%")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--trea_dir', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='m'); ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct'); ap.add_argument('--concurrency', type=int, default=16)
    asyncio.run(main(ap.parse_args()))
