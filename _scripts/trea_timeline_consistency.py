"""TREA answer-timeline consistency, per subtask.

TREA has NO ground-truth timeline (only answer choices). So we measure
SELF-consistency: does the model's own generated timeline imply the same
answer the model emitted?

Per subtask:
  order:    find anchor event in own timeline; the before/after neighbor's label
            should lex-match the predicted answer.
  count:    number of distinct events (distinct) / target-instance count in own
            timeline should equal the predicted integer.
  duration: longest/shortest segment's label should lex-match predicted answer.
"""
import json, re, sys
from collections import defaultdict
import numpy as np

STOP={'the','a','an','of','and','or','is','are','was','were','to','in','on','at','it','this','that',
      'sound','sounds','noise','with','by','for','from','occurs','occur','event','events','time','times','timeline'}
STEM=[('ies','y'),('ing',''),('ed',''),('es',''),('s','')]
def stem(w):
    w=w.lower()
    if len(w)<=3: return w
    for sf,r in STEM:
        if w.endswith(sf) and len(w)-len(sf)>=3: return w[:-len(sf)]+r
    return w
def toks(s):
    s=re.sub(r'[^a-zA-Z0-9]+',' ',str(s).lower())
    return {stem(t) for t in s.split() if len(t)>=3 and t not in STOP}

def parse_segs(text):
    m=re.search(r'<think>(.*?)</think>',text,re.DOTALL)
    body=m.group(1) if m else text
    pat=r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out=[]
    for mm in re.finditer(pat,body,re.DOTALL):
        s,e=float(mm.group(1)),float(mm.group(2))
        lbl=mm.group(3).strip().rstrip('.').strip()
        if e>s: out.append((s,e,lbl))
    return out

ORD=['first','second','third','fourth','fifth','last']

def consistent_order(q, pred, segs):
    if re.search(r'\b(after|follow)\b', q, re.I): direction='after'
    elif re.search(r'\b(before|preced\w*|prior)\b', q, re.I): direction='before'
    else: return None
    am=re.search(r"'([^']+)'", q) or re.search(r'after ([a-z ]+)\?', q, re.I)
    anchor = am.group(1) if am else None
    if not anchor: return None
    at=toks(anchor)
    if not at: return None
    sorted_segs=sorted(segs,key=lambda x:x[0])
    aidx=next((i for i,(s,e,l) in enumerate(sorted_segs) if toks(l)&at), None)
    if aidx is None: return None
    nidx = aidx+1 if direction=='after' else aidx-1
    if not (0<=nidx<len(sorted_segs)): return None
    # own-timeline implied answer = neighbor label; consistent if pred lex-matches it
    return bool(toks(sorted_segs[nidx][2]) & toks(pred))

def consistent_count(q, pred, segs):
    try: pred_n=int(re.search(r'\d+', str(pred)).group(0))
    except: return None
    # distinct vs instance
    if re.search(r'distinct|different|unique|categor|types|sources', q, re.I):
        clusters=[]
        for (_,_,l) in segs:
            lt=toks(l)
            if not lt: continue
            if not any(lt&c for c in clusters): clusters.append(set(lt))
            else:
                for c in clusters:
                    if lt&c: c.update(lt); break
        return len(clusters)==pred_n
    else:
        tm=re.search(r"'([^']+)'", q)
        if not tm: return None
        tt=toks(tm.group(1))
        if not tt: return None
        cnt=sum(1 for (_,_,l) in segs if toks(l)&tt)
        return cnt==pred_n

def consistent_duration(q, pred, segs):
    if len(segs)<2: return None
    short=re.search(r'short|smallest|brief|least|minim', q, re.I)
    extreme='shortest' if short else 'longest'
    durs=[(i, e-s) for i,(s,e,_) in enumerate(segs)]
    idx = min(durs,key=lambda x:x[1])[0] if extreme=='shortest' else max(durs,key=lambda x:x[1])[0]
    return bool(toks(segs[idx][2]) & toks(pred))

def run(trea_dir, label):
    print(f"\n=== {label} ===")
    overall=defaultdict(lambda:[0,0])  # consistent, total (measurable)
    for sub, fn in [('order',consistent_order),('count',consistent_count),('duration',consistent_duration)]:
        d=json.load(open(f'{trea_dir}/{sub}_results.json'))
        cons=0; meas=0; correct_and_cons=0; correct=0
        for r in d:
            pred=r.get('pred_text','')
            if pred=='<no_match>': continue
            segs=parse_segs(r.get('response',''))
            if not segs: continue
            res=fn(r.get('question',''), pred, segs)
            if res is None: continue
            meas+=1
            if res: cons+=1
            if r.get('correct'):
                correct+=1
                if res: correct_and_cons+=1
        rate = 100*cons/meas if meas else float('nan')
        print(f"  {sub:<10} consistency={rate:5.1f}% ({cons}/{meas} measurable)")
        overall['all'][0]+=cons; overall['all'][1]+=meas
    a=overall['all']
    print(f"  {'OVERALL':<10} consistency={100*a[0]/a[1]:.1f}% ({a[0]}/{a[1]})")

if __name__=='__main__':
    base='/home1/irteam/Qwen2Audio-GRPO/Eval'
    run(f'{base}/sft_paper_final_rat_v4/trea', 'V4 GRA (SFT)')
    run(f'{base}/grpo_paper_final_rat_v4_jaccard/trea', 'V4 +TCRR (jaccard)')
