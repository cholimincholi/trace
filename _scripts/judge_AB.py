"""A/B consistency judge for TREA final answers (72B LLM judge).
Splits each model <think> into [timeline segments] + [rationale sentence], then:
  A = does the final answer follow the TIMELINE SEGMENTS alone?  (answer uses grounding)
  B = does the final answer match the model's OWN RATIONALE conclusion? (answer follows its reasoning)
NOT the old R-axis (which fed the whole think). Here segments and rationale are separated.
"""
import json, re, asyncio, argparse
from collections import defaultdict, Counter
from openai import AsyncOpenAI

def extract_think(resp):
    m = re.search(r'<think>(.*?)</think>', resp, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r'<think>(.*)', resp, re.DOTALL)
    return m.group(1).strip() if m else ""

RAT = re.compile(r'(?:(?<=\.)\s+|^)('
    r'(?:The|This)\s+(?:first|second|third|fourth|fifth|last|\w+(?:st|nd|rd|th))\s+(?:segment|event|sound)'
    r'|(?:The|This)\s+segment\s+(?:after|before|that|with)'
    r'|(?:The|This)\s+event\s+(?:after|before|that)'
    r'|(?:Looking at|On|Comparing|Based on|According to)\b'
    r'|The\s+timeline\s+shows'
    r'|There\s+(?:are|is)\s+\d'
    r'|The\s+(?:longest|shortest)(?:-duration)?'
    r')', re.I)
SEG = re.compile(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)'
                 r'(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)', re.DOTALL)

def split_think(th):
    m = RAT.search(th)
    seg_text, rationale = (th[:m.start()].strip(), th[m.start():].strip()) if m else (th, '')
    segs = [(float(a), float(b), c.strip().rstrip('.').strip()) for a, b, c in SEG.findall(seg_text)]
    return segs, rationale

def fmt_segs(segs):
    return "\n".join(f"  {i+1}. [{s:.2f}-{e:.2f}s] {l}" for i,(s,e,l) in enumerate(segs))

A_PROMPT = """You are evaluating an audio question-answering model.

Question: {q}
The model's perceived sound-event timeline (start-end seconds : description):
{segs}

The model's final answer: "{pred}"

Task: Using ONLY the timeline above (ignore any separate reasoning text), decide whether "{pred}" is the answer that correctly follows from this timeline.
- Ordering: find the anchor event, check the requested neighbor (before/after/nth).
- Counting: count from the timeline as asked (distinct sound TYPES vs instances; repeated identical sounds are ONE type).
- Duration: compare the segment lengths (end-start).
Reply with exactly YES or NO."""

B_PROMPT = """You are checking whether a model's final answer is consistent with its OWN stated reasoning step. You are NOT judging whether the reasoning is correct.

Question: {q}
The model's reasoning conclusion: "{rat}"
Reference timeline (use ONLY to resolve any time spans named in the reasoning):
{segs}

The model's final answer: "{pred}"

Task: Does the final answer "{pred}" match what the reasoning conclusion points to? If the reasoning names a time span (e.g. "at 5.41-9.64s"), resolve it to that segment's sound description and compare to the answer. If the reasoning states a number, compare that number to the answer. Judge ONLY answer-vs-reasoning agreement, not factual correctness.
Reply with exactly YES or NO."""

async def ask(client, model, prompt, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(model=model,
                messages=[{"role":"user","content":prompt}], temperature=0.0, max_tokens=4, timeout=60)
            raw = r.choices[0].message.content.strip().upper()
            if raw.startswith('YES'): return True
            if raw.startswith('NO'): return False
        except Exception as e:
            return None
        return None

async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    samples = []
    for sub in ['order','count','duration']:
        for r in json.load(open(f"{a.trea_dir}/{sub}_results.json")):
            pred = r.get('pred_text','')
            if pred == '<no_match>' or not pred: continue
            segs, rat = split_think(extract_think(r.get('response','')))
            if not segs: continue
            samples.append(dict(id=r.get('id'), subtask=sub, question=r.get('question',''),
                                pred=pred, gt=str(r.get('correct_text','')), E=bool(r.get('correct')),
                                segs=segs, rationale=rat))
    sg = lambda s: fmt_segs(s['segs'])
    A = await asyncio.gather(*[ask(client, a.model, A_PROMPT.format(q=s['question'], segs=sg(s), pred=s['pred']), sem) for s in samples])
    B = await asyncio.gather(*[ask(client, a.model, B_PROMPT.format(q=s['question'], rat=s['rationale'], segs=sg(s), pred=s['pred']), sem) if s['rationale'] else _none() for s in samples])
    for s,x,y in zip(samples,A,B):
        s['A']=x; s['B']=y; s['segs']=[[round(a,2),round(b,2),l] for a,b,l in s['segs']]
    json.dump(samples, open(a.output,'w'), indent=2, ensure_ascii=False)

    # tally
    by = defaultdict(lambda: dict(n=0, Aok=0, Bok=0, An=0, Bn=0))
    joint = Counter()
    for s in samples:
        g=by[s['subtask']]; o=by['Overall']
        for grp in (g,o):
            grp['n']+=1
            if s['A'] is not None: grp['An']+=1; grp['Aok']+= (s['A'] is True)
            if s['B'] is not None: grp['Bn']+=1; grp['Bok']+= (s['B'] is True)
        joint[(s['A'], s['B'])]+=1
    print(f"=== {a.label} (n={len(samples)}) ===")
    print(f"{'task':<9}{'n':>5}{'A: ans follows TIMELINE':>26}{'B: ans follows RATIONALE':>27}")
    for t in ['order','count','duration','Overall']:
        g=by[t]
        ar = 100*g['Aok']/g['An'] if g['An'] else float('nan')
        br = 100*g['Bok']/g['Bn'] if g['Bn'] else float('nan')
        print(f"{t:<9}{g['n']:>5}{ar:>22.1f} %{br:>23.1f} %")
    print("\njoint (A,B) distribution:")
    for k in sorted(joint, key=str): print(f"   A={k[0]} B={k[1]}: {joint[k]}")

async def _none(): return None

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--trea_dir', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='m'); ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct'); ap.add_argument('--concurrency', type=int, default=32)
    asyncio.run(main(ap.parse_args()))
