"""Separate self-consistency into two stages:

  (A) TL → Reasoning step: model's own-timeline implies an answer-segment (or count);
                           reasoning step (time-ref / count statement) matches it
  (B) Reasoning step → Answer: reasoning step's pointed segment label / count
                               matches the final pred_text

Per-subtask logic:
  ordering : anchor in TL → expected_idx (after/before); time-ref points there (A);
             label of time-ref segment lex-matches pred (B)
  position : Nth segment in sorted TL; time-ref points to it (A);
             label of time-ref seg lex-matches pred (B)
  duration : longest/shortest in TL; time-ref points there (A);
             label of time-ref seg lex-matches pred (B)
  counting_distinct : reasoning_N (extracted from rationale) vs TL distinct count (A);
                      reasoning_N vs pred_n (B)
  counting_instance : reasoning_N vs target-instance count in TL (A);
                      reasoning_N vs pred_n (B)
"""
import json, re, os, sys
from collections import defaultdict

STOP={'the','a','an','of','and','or','is','are','was','were','to','in','on','at','it','this','that','sound','sounds','noise','with','by','for','from','occurs','occur','event','events','time','times','timeline'}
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

ORDINAL_WORDS=['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth','last']

def extract_think(r):
    m=re.search(r'<think>(.*?)</think>',r,re.DOTALL); return m.group(1) if m else r

def parse_segments(text):
    pat=r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out=[]
    for m in re.finditer(pat,text,re.DOTALL):
        s,e=float(m.group(1)),float(m.group(2))
        lbl=m.group(3).strip().rstrip('.').strip()
        if e>s: out.append((s,e,lbl))
    return out

def extract_timeref(text):
    ms=list(re.finditer(r'\b(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s\b', text))
    if not ms: return None
    return (float(ms[-1].group(1)), float(ms[-1].group(2)))

def closest_idx(segs, tr):
    if not segs or tr is None: return None
    mid=(tr[0]+tr[1])/2; best,best_d=-1,float('inf')
    for i,(s,e,_) in enumerate(segs):
        d=abs((s+e)/2-mid)
        if d<best_d: best_d,best=d,i
    return best

def extract_count_in_rationale(text):
    """Extract N from 'There are N' / 'occurs N times' / 'distinct events count is N' patterns
    (look at last such mention, after segment parsing typically)."""
    pats=[
        r'(?:there are|are)\s+(\d+)\s+distinct',
        r'(\d+)\s+distinct\s+(?:sound\s+)?events',
        r'distinct\s+events\s+count\s+is\s+(\d+)',
        r'(?:occurs|repeated|appears)\s+(\d+)\s+times?',
        r'(\d+)\s+times?\s+on\s+the\s+timeline',
        r'queried\s+event\s+occurs\s+(\d+)',
    ]
    for pat in pats:
        ms=list(re.finditer(pat, text, re.IGNORECASE))
        if ms: return int(ms[-1].group(1))
    return None


def check(sample):
    """Return (tl_to_reason, reason_to_ans), each True/False/None."""
    sub=sample.get('subtask','?')
    response=sample.get('response','')
    pred=sample.get('pred_answer', sample.get('pred_text',''))
    q=sample.get('Q','')
    if pred=='<no_match>': return (None, None)
    think=extract_think(response)
    segs=parse_segments(think)
    if not segs: return (None, None)
    tr=extract_timeref(think)
    sorted_segs=sorted(segs, key=lambda x:x[0])

    if sub=='ordering':
        qm=re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        if re.search(r'\b(after|follow|succeed)\b', qm, re.IGNORECASE): direction='after'
        elif re.search(r'\b(before|preced\w*|prior)\b', qm, re.IGNORECASE): direction='before'
        else: return (None, None)
        am=re.search(r"['\"]([^'\"]+)['\"]", q)
        if not am: return (None, None)
        atoks=toks(am.group(1))
        if not atoks: return (None, None)
        anchor_idx=None
        for i,(s,e,l) in enumerate(sorted_segs):
            if toks(l) & atoks: anchor_idx=i; break
        if anchor_idx is None: return (None, None)
        exp_idx = anchor_idx+1 if direction=='after' else anchor_idx-1
        if not (0<=exp_idx<len(sorted_segs)): return (None, None)
        if tr is None: return (False, None)
        ra_idx=closest_idx(sorted_segs, tr)
        tl_to_r = (ra_idx==exp_idx)
        # reason→ans: label of reasoning-pointed segment lex-matches pred
        r2a = bool(toks(sorted_segs[ra_idx][2]) & toks(pred))
        return (tl_to_r, r2a)

    if sub=='position':
        qm=re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        m=re.search(rf'\b({"|".join(ORDINAL_WORDS)})\b', qm, re.IGNORECASE)
        if not m: return (None, None)
        ostr=m.group(1).lower()
        exp_idx = len(sorted_segs)-1 if ostr=='last' else ORDINAL_WORDS.index(ostr)
        if not (0<=exp_idx<len(sorted_segs)): return (False, None)
        if tr is None: return (False, None)
        ra_idx=closest_idx(sorted_segs, tr)
        tl_to_r=(ra_idx==exp_idx)
        r2a=bool(toks(sorted_segs[ra_idx][2]) & toks(pred))
        return (tl_to_r, r2a)

    if sub=='duration':
        qm=re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        long_p=re.search(r'\b(longest|long|largest|greatest|most|maximum)\b', qm, re.IGNORECASE)
        short_p=re.search(r'\b(shortest|short|smallest|briefest|least|minimum)\b', qm, re.IGNORECASE)
        extreme='shortest' if short_p else ('longest' if long_p else None)
        if not extreme: return (None, None)
        durs=[(i, e-s) for i,(s,e,_) in enumerate(segs)]
        exp_idx = max(durs, key=lambda x:x[1])[0] if extreme=='longest' else min(durs, key=lambda x:x[1])[0]
        if tr is None: return (False, None)
        ra_idx=closest_idx(segs, tr)
        tl_to_r=(ra_idx==exp_idx)
        r2a=bool(toks(segs[ra_idx][2]) & toks(pred))
        return (tl_to_r, r2a)

    if sub=='counting_distinct':
        labels=[l for (_,_,l) in segs]
        clusters=[]
        for l in labels:
            lt=toks(l)
            if not lt: continue
            matched=False
            for cl in clusters:
                if lt & cl: cl.update(lt); matched=True; break
            if not matched: clusters.append(set(lt))
        tl_n=len(clusters)
        rs_n=extract_count_in_rationale(think)
        try: pred_n=int(re.search(r'\d+', str(pred)).group(0))
        except: return (None, None)
        if rs_n is None: return (None, None)
        return (rs_n==tl_n, rs_n==pred_n)

    if sub=='counting_instance':
        tm=re.search(r"['\"]([^'\"]+)['\"]", q)
        if not tm: return (None, None)
        ttoks=toks(tm.group(1))
        if not ttoks: return (None, None)
        tl_n=sum(1 for (_,_,l) in segs if toks(l) & ttoks)
        rs_n=extract_count_in_rationale(think)
        try: pred_n=int(re.search(r'\d+', str(pred)).group(0))
        except: return (None, None)
        if rs_n is None: return (None, None)
        return (rs_n==tl_n, rs_n==pred_n)

    return (None, None)


def main(in_path, val_meta, rval_src, label):
    data=json.load(open(in_path))
    if isinstance(data, dict): data=data.get('annotation', data)
    val_map={}
    try:
        meta=json.load(open(val_meta))['annotation']
        val_map={m['sample_id']: m for m in meta}
    except: pass
    try:
        rv=json.load(open(rval_src))['annotation']
        for s in rv:
            sid=s.get('recipe_id') or s.get('sample_id')
            val_map.setdefault(sid, {}).update({'Q': s.get('Q','')})
    except: pass
    for s in data:
        sid=s.get('recipe_id')
        if not s.get('Q') and sid in val_map: s['Q']=val_map[sid].get('Q','')

    ct=defaultdict(int)
    per_sub=defaultdict(lambda: defaultdict(int))
    for s in data:
        a, b = check(s)
        sub=s.get('subtask','?')
        correct=bool(s.get('answer_correct', s.get('correct',0)))
        ct['total']+=1
        per_sub[sub]['total']+=1
        if a is not None:
            ct['a_total']+=1; per_sub[sub]['a_total']+=1
            if a: ct['a_ok']+=1; per_sub[sub]['a_ok']+=1
        if b is not None:
            ct['b_total']+=1; per_sub[sub]['b_total']+=1
            if b: ct['b_ok']+=1; per_sub[sub]['b_ok']+=1
        if a is not None and b is not None:
            ct['ab_total']+=1
            if a and b: ct['ab_ok']+=1
            if a and not b: ct['a_only']+=1
            if not a and b: ct['b_only']+=1
            if not a and not b: ct['neither']+=1

    print(f"\n=== {label} ===")
    print(f"Total samples (n={ct['total']})")
    print(f"\n(A) TL → Reasoning step consistency:")
    print(f"    {ct['a_ok']}/{ct['a_total']} = {100*ct['a_ok']/ct['a_total']:.1f}% (where measurable)")
    print(f"(B) Reasoning step → Answer consistency:")
    print(f"    {ct['b_ok']}/{ct['b_total']} = {100*ct['b_ok']/ct['b_total']:.1f}% (where measurable)")
    print(f"\nJoint (both measurable, n={ct['ab_total']}):")
    print(f"  Both ok:       {ct['ab_ok']:>3} ({100*ct['ab_ok']/ct['ab_total']:.1f}%)")
    print(f"  Only A ok:     {ct['a_only']:>3} ({100*ct['a_only']/ct['ab_total']:.1f}%)  -- TL→reason OK but reason→answer broken")
    print(f"  Only B ok:     {ct['b_only']:>3} ({100*ct['b_only']/ct['ab_total']:.1f}%)  -- TL→reason broken but reason→answer OK")
    print(f"  Neither:       {ct['neither']:>3} ({100*ct['neither']/ct['ab_total']:.1f}%)")

    print(f"\n{'subtask':<22} {'A(%)':<10} {'B(%)':<10}")
    for sub,v in per_sub.items():
        a_pct = 100*v['a_ok']/v['a_total'] if v['a_total'] else float('nan')
        b_pct = 100*v['b_ok']/v['b_total'] if v['b_total'] else float('nan')
        print(f"{sub:<22} {a_pct:>5.1f}% ({v['a_ok']:>3}/{v['a_total']:<3}) {b_pct:>5.1f}% ({v['b_ok']:>3}/{v['b_total']:<3})")
    return ct


if __name__=='__main__':
    base='/home1/irteam/Qwen2Audio-GRPO'
    vm=f'{base}/_DATASETS/Reasoning_v1/metadata/val_metadata.json'
    rv=f'{base}/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json'
    c1=main(f'{base}/Eval/sft_paper_final_rat_v3/reasoning_val.json/all_results.json', vm, rv, 'SFT v3')
    c2=main(f'{base}/Eval/grpo_paper_final_rat_v3_jaccard/reasoning_val.json/all_results.json', vm, rv, 'v3+Jaccard')

    print(f"\n=== ΔGRPO ===")
    a1=100*c1['a_ok']/c1['a_total']; a2=100*c2['a_ok']/c2['a_total']
    b1=100*c1['b_ok']/c1['b_total']; b2=100*c2['b_ok']/c2['b_total']
    print(f"  (A) TL→Reasoning: {a1:.1f}% → {a2:.1f}% (Δ={a2-a1:+.1f}pp)")
    print(f"  (B) Reasoning→Answer: {b1:.1f}% → {b2:.1f}% (Δ={b2-b1:+.1f}pp)")
