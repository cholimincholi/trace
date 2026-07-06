"""Classify wrong samples by Model's own-timeline reasoning consistency.

REASONING_FAIL = Model's rationale (time reference / count) does NOT match
                  the expected answer segment within the model's OWN timeline.
                  (Timeline correctness vs audio is irrelevant here.)

AUDIO_FAIL    = Reasoning step on model's own timeline is consistent,
                  but the timeline itself is wrong vs audio (so the answer
                  is wrong even though reasoning is internally consistent).

PARSER_FAIL   = pred = '<no_match>' (existing).

Per-subtask check:
  ordering    : Find anchor segment in model timeline; expected = next/prev segment;
                rationale time-ref must point to that.
  position    : Sort segments by start time; expected = N-th segment;
                rationale time-ref must point to N-th.
  duration    : Compute (end - start) for each segment; expected = longest/shortest;
                rationale time-ref must point to that.
  count_dist  : Estimate distinct types in timeline (lex cluster); answer must match.
  count_inst  : Count occurrences of target (lex) in timeline; answer must match.
"""
import json, re, os, argparse
from collections import defaultdict

# --------- text utils ---------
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
    m=re.search(r'<think>(.*?)</think>',r,re.DOTALL)
    return m.group(1) if m else r

def parse_segments_with_labels(text):
    """Parse model's think timeline segments and find the rationale time-ref."""
    pat=r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out=[]
    for m in re.finditer(pat,text,re.DOTALL):
        s,e=float(m.group(1)),float(m.group(2))
        lbl=m.group(3).strip().rstrip('.').strip()
        if e>s: out.append((s,e,lbl))
    return out

def extract_rationale_timeref(text):
    """Find rationale time reference (e.g. '0.00-5.02s' as last span mention)."""
    # Search for time range in the LAST sentence (after last segment-like timestamp)
    # Patterns: '0.00-5.02s', '0.00 to 5.02s', etc.
    matches = list(re.finditer(r'\b(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s\b', text))
    if not matches: return None
    # Return last
    last = matches[-1]
    return (float(last.group(1)), float(last.group(2)))

def closest_segment_idx(segments, time_ref):
    """Find which segment the time_ref points to (closest by midpoint)."""
    if not segments or time_ref is None: return None
    ref_mid = (time_ref[0]+time_ref[1])/2
    best, best_d = -1, float('inf')
    for i,(s,e,_) in enumerate(segments):
        seg_mid=(s+e)/2
        d = abs(seg_mid - ref_mid)
        if d < best_d:
            best_d = d; best = i
    return best

# --------- per-subtask classification ---------
def classify(sample):
    sub = sample.get('subtask','?')
    response = sample.get('response','')
    pred = sample.get('pred_answer', sample.get('pred_text',''))
    gt = sample.get('gt_answer', sample.get('correct_text',''))
    q = sample.get('Q','')

    if pred == '<no_match>':
        return 'PARSER'

    think = extract_think(response)
    segments = parse_segments_with_labels(think)
    if not segments:
        return 'PARSER'  # no segments parsed

    time_ref = extract_rationale_timeref(think)
    # Sort segments by start time
    seg_sorted = sorted(segments, key=lambda x: x[0])

    if sub == 'ordering':
        # Extract anchor and direction from Q
        q_main = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        if re.search(r'\b(after|follow|succeed)\b', q_main, re.IGNORECASE):
            direction = 'after'
        elif re.search(r'\b(before|preced\w*|prior)\b', q_main, re.IGNORECASE):
            direction = 'before'
        else:
            return 'AUDIO'  # can't extract direction → can't check reasoning
        anchor_m = re.search(r"['\"]([^'\"]+)['\"]", q)
        if not anchor_m: return 'AUDIO'
        anchor_tokens = toks(anchor_m.group(1))
        if not anchor_tokens: return 'AUDIO'
        # Find anchor segment by lex match in own timeline
        anchor_idx = None
        for i,(s,e,lbl) in enumerate(seg_sorted):
            if toks(lbl) & anchor_tokens:
                anchor_idx = i; break
        if anchor_idx is None:
            # Anchor not in model timeline → audio fail (can't reason)
            return 'AUDIO'
        # Expected segment
        if direction == 'after':
            exp_idx = anchor_idx + 1
        else:
            exp_idx = anchor_idx - 1
        if not (0 <= exp_idx < len(seg_sorted)):
            return 'AUDIO'  # out of bounds, model's timeline can't answer
        if time_ref is None:
            return 'REASONING'
        # Rationale time-ref must point to exp_idx
        rat_idx = closest_segment_idx(seg_sorted, time_ref)
        return 'REASONING' if rat_idx != exp_idx else 'AUDIO'

    if sub == 'position':
        q_main = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        m = re.search(rf'\b({"|".join(ORDINAL_WORDS)})\b', q_main, re.IGNORECASE)
        if not m: return 'AUDIO'
        ordinal_str = m.group(1).lower()
        if ordinal_str == 'last':
            exp_idx = len(seg_sorted) - 1
        else:
            exp_idx = ORDINAL_WORDS.index(ordinal_str)
        if not (0 <= exp_idx < len(seg_sorted)):
            return 'REASONING'  # asking for Nth but timeline only has M<N → reasoning fail
        if time_ref is None:
            return 'REASONING'
        rat_idx = closest_segment_idx(seg_sorted, time_ref)
        return 'REASONING' if rat_idx != exp_idx else 'AUDIO'

    if sub == 'duration':
        q_main = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        long_pat = re.search(r'\b(longest|long|largest|greatest|most|maximum)\b', q_main, re.IGNORECASE)
        short_pat = re.search(r'\b(shortest|short|smallest|briefest|least|minimum)\b', q_main, re.IGNORECASE)
        extreme = 'shortest' if short_pat else ('longest' if long_pat else None)
        if not extreme: return 'AUDIO'
        durs = [(i, e - s) for i,(s,e,_) in enumerate(segments)]
        if extreme == 'longest':
            exp_idx = max(durs, key=lambda x: x[1])[0]
        else:
            exp_idx = min(durs, key=lambda x: x[1])[0]
        if time_ref is None:
            return 'REASONING'
        rat_idx = closest_segment_idx(segments, time_ref)
        return 'REASONING' if rat_idx != exp_idx else 'AUDIO'

    if sub == 'counting_distinct':
        # Count distinct lex clusters in timeline labels
        labels = [lbl for (_,_,lbl) in segments]
        clusters = []
        for lbl in labels:
            lt = toks(lbl)
            if not lt: continue
            matched = False
            for cl in clusters:
                if lt & cl:
                    cl.update(lt)
                    matched = True; break
            if not matched:
                clusters.append(set(lt))
        tl_distinct = len(clusters)
        try:
            pred_n = int(re.search(r'\d+', str(pred)).group(0))
        except Exception:
            return 'PARSER'
        return 'REASONING' if pred_n != tl_distinct else 'AUDIO'

    if sub == 'counting_instance':
        target_m = re.search(r"['\"]([^'\"]+)['\"]", q)
        if not target_m: return 'AUDIO'
        target_tokens = toks(target_m.group(1))
        if not target_tokens: return 'AUDIO'
        tl_count = sum(1 for (_,_,lbl) in segments if toks(lbl) & target_tokens)
        try:
            pred_n = int(re.search(r'\d+', str(pred)).group(0))
        except Exception:
            return 'PARSER'
        return 'REASONING' if pred_n != tl_count else 'AUDIO'

    return 'AUDIO'


def main(args):
    data = json.load(open(args.input))
    if isinstance(data, dict): data = data.get('annotation', data)
    val_meta_map = {}
    # Also load val_metadata to get Q for samples without Q
    try:
        meta = json.load(open(args.val_metadata))['annotation']
        val_meta_map = {m['sample_id']: m for m in meta}
    except Exception:
        pass
    # Load r-val source (sft_mcq_v2_val_think.json) for Q
    try:
        rv = json.load(open(args.rval_source))['annotation']
        for s in rv:
            sid = s.get('recipe_id') or s.get('sample_id')
            if sid not in val_meta_map:
                val_meta_map[sid] = {}
            val_meta_map[sid].update({'Q': s.get('Q',''), 'options': s.get('options',[])})
    except Exception:
        pass

    wrong = [s for s in data if not s.get('answer_correct', s.get('correct', 0))]
    print(f"Total: {len(data)}, wrong: {len(wrong)}")

    # Augment samples with Q from val_metadata if missing
    for s in wrong:
        sid = s.get('recipe_id')
        if not s.get('Q') and sid in val_meta_map:
            s['Q'] = val_meta_map[sid].get('Q','')

    cat = defaultdict(lambda: defaultdict(int))
    for s in wrong:
        cls = classify(s)
        sub = s.get('subtask','?')
        cat[sub]['total'] += 1
        cat[sub][cls.lower()] += 1
        s['_cls'] = cls

    print(f"\n{'subtask':<22} {'wrong':<7} {'AUDIO':<7} {'REASONING':<11} {'PARSER':<7}")
    total = defaultdict(int)
    for sub, v in cat.items():
        print(f"{sub:<22} {v['total']:<7} {v.get('audio',0):<7} {v.get('reasoning',0):<11} {v.get('parser',0):<7}")
        for k in ['audio','reasoning','parser','total']:
            total[k] += v.get(k,0)
    print(f"{'TOTAL':<22} {total['total']:<7} {total['audio']:<7} {total['reasoning']:<11} {total['parser']:<7}")
    print(f"\nProportions: AUDIO {100*total['audio']/total['total']:.1f}%, REASONING {100*total['reasoning']/total['total']:.1f}%, PARSER {100*total['parser']/total['total']:.1f}%")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({
        'per_subtask': {k:dict(v) for k,v in cat.items()},
        'samples': [{k:v for k,v in s.items() if k not in ('_cls',)} | {'cls': s['_cls']} for s in wrong]
    }, open(args.output,'w'), indent=2)
    print(f"\nSaved → {args.output}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--val_metadata', default='/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/metadata/val_metadata.json')
    p.add_argument('--rval_source', default='/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json')
    args = p.parse_args()
    main(args)
