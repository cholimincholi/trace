"""When TL-derived answer ≠ actual pred (answer), does the reasoning step
follow TL or follow the answer?

For ordering/position/duration: segments are the unit.
  TL_idx       = expected segment idx implied by TL (e.g., N-th, anchor±1, longest)
  reason_idx   = segment closest to reasoning step's time-ref
  answer_idx   = segment whose label lex-matches pred_text best (first match)

For counting:
  TL_n         = count derivable from TL labels
  reason_n     = N extracted from reasoning step ("There are N", "occurs N times")
  answer_n     = parsed integer in pred

We restrict to samples where TL ≠ answer (TL_idx != answer_idx or TL_n != answer_n),
then split reason∈{follows_TL, follows_answer, other} × correct/wrong.
"""
import json, re, os, sys
from collections import defaultdict
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO/_scripts')
from check_two_consistencies import (toks, parse_segments, extract_timeref, closest_idx,
                                      extract_think, extract_count_in_rationale,
                                      ORDINAL_WORDS)

def lex_best_idx(segs, target):
    """First segment whose label lex-matches target (pred_text); None if none."""
    tt = toks(target)
    if not tt: return None
    best, best_n = None, 0
    for i,(s,e,l) in enumerate(segs):
        ov = len(toks(l) & tt)
        if ov > best_n:
            best_n = ov; best = i
    return best


def analyze(sample):
    """Return dict with keys: status (UNUSABLE/TL=ANS/TL!=ANS),
    follows ('TL'/'ANS'/'OTHER'/None), correct (bool)."""
    sub = sample.get('subtask','?')
    response = sample.get('response','')
    pred = sample.get('pred_answer', sample.get('pred_text',''))
    q = sample.get('Q','')
    correct = bool(sample.get('answer_correct', sample.get('correct',0)))
    if pred == '<no_match>': return None
    think = extract_think(response)
    segs = parse_segments(think)
    if not segs: return None
    tr = extract_timeref(think)
    sorted_segs = sorted(segs, key=lambda x:x[0])

    # Compute TL_idx, reason_idx, answer_idx (segment unit)
    if sub == 'ordering':
        qm = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        if re.search(r'\b(after|follow|succeed)\b', qm, re.IGNORECASE): direction='after'
        elif re.search(r'\b(before|preced\w*|prior)\b', qm, re.IGNORECASE): direction='before'
        else: return None
        am = re.search(r"['\"]([^'\"]+)['\"]", q)
        if not am: return None
        atoks = toks(am.group(1))
        if not atoks: return None
        anchor_idx = next((i for i,(s,e,l) in enumerate(sorted_segs) if toks(l) & atoks), None)
        if anchor_idx is None: return None
        tl_idx = anchor_idx + 1 if direction=='after' else anchor_idx - 1
        if not (0 <= tl_idx < len(sorted_segs)): return None
        reason_idx = closest_idx(sorted_segs, tr) if tr else None
        answer_idx = lex_best_idx(sorted_segs, pred)
        return _compare_segment(tl_idx, reason_idx, answer_idx, correct, sub)

    if sub == 'position':
        qm = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        m = re.search(rf'\b({"|".join(ORDINAL_WORDS)})\b', qm, re.IGNORECASE)
        if not m: return None
        ostr = m.group(1).lower()
        tl_idx = len(sorted_segs)-1 if ostr=='last' else ORDINAL_WORDS.index(ostr)
        if not (0 <= tl_idx < len(sorted_segs)): return None
        reason_idx = closest_idx(sorted_segs, tr) if tr else None
        answer_idx = lex_best_idx(sorted_segs, pred)
        return _compare_segment(tl_idx, reason_idx, answer_idx, correct, sub)

    if sub == 'duration':
        qm = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        long_p = re.search(r'\b(longest|long|largest|greatest|most|maximum)\b', qm, re.IGNORECASE)
        short_p = re.search(r'\b(shortest|short|smallest|briefest|least|minimum)\b', qm, re.IGNORECASE)
        extreme = 'shortest' if short_p else ('longest' if long_p else None)
        if not extreme: return None
        durs = [(i, e-s) for i,(s,e,_) in enumerate(segs)]
        tl_idx = max(durs, key=lambda x:x[1])[0] if extreme=='longest' else min(durs, key=lambda x:x[1])[0]
        reason_idx = closest_idx(segs, tr) if tr else None
        answer_idx = lex_best_idx(segs, pred)
        return _compare_segment(tl_idx, reason_idx, answer_idx, correct, sub)

    if sub in ('counting_distinct','counting_instance'):
        try: pred_n = int(re.search(r'\d+', str(pred)).group(0))
        except: return None
        reason_n = extract_count_in_rationale(think)
        if reason_n is None: return None
        if sub == 'counting_distinct':
            labels = [l for (_,_,l) in segs]
            clusters = []
            for l in labels:
                lt = toks(l)
                if not lt: continue
                matched = False
                for cl in clusters:
                    if lt & cl: cl.update(lt); matched=True; break
                if not matched: clusters.append(set(lt))
            tl_n = len(clusters)
        else:
            tm = re.search(r"['\"]([^'\"]+)['\"]", q)
            if not tm: return None
            ttoks = toks(tm.group(1))
            if not ttoks: return None
            tl_n = sum(1 for (_,_,l) in segs if toks(l) & ttoks)
        return _compare_count(tl_n, reason_n, pred_n, correct, sub)

    return None


def _compare_segment(tl_idx, reason_idx, ans_idx, correct, sub):
    if ans_idx is None or reason_idx is None: return None
    if tl_idx == ans_idx:
        return {'status':'TL=ANS', 'correct': correct, 'sub': sub}
    # TL != ANS
    if reason_idx == tl_idx:
        follows = 'TL'
    elif reason_idx == ans_idx:
        follows = 'ANS'
    else:
        follows = 'OTHER'
    return {'status':'TL!=ANS', 'follows': follows, 'correct': correct, 'sub': sub}


def _compare_count(tl_n, reason_n, ans_n, correct, sub):
    if tl_n == ans_n:
        return {'status':'TL=ANS', 'correct': correct, 'sub': sub}
    if reason_n == tl_n:
        follows = 'TL'
    elif reason_n == ans_n:
        follows = 'ANS'
    else:
        follows = 'OTHER'
    return {'status':'TL!=ANS', 'follows': follows, 'correct': correct, 'sub': sub}


def run(path, val_meta, rval_src, label):
    data = json.load(open(path))
    if isinstance(data, dict): data = data.get('annotation', data)
    val_map = {}
    try:
        meta = json.load(open(val_meta))['annotation']
        val_map = {m['sample_id']: m for m in meta}
    except: pass
    try:
        rv = json.load(open(rval_src))['annotation']
        for s in rv:
            sid = s.get('recipe_id') or s.get('sample_id')
            val_map.setdefault(sid, {}).update({'Q': s.get('Q','')})
    except: pass
    for s in data:
        sid = s.get('recipe_id')
        if not s.get('Q') and sid in val_map: s['Q'] = val_map[sid].get('Q','')

    ct = defaultdict(int)
    for s in data:
        r = analyze(s)
        if r is None: continue
        ct['analyzable'] += 1
        if r['status'] == 'TL=ANS':
            ct['tl_eq_ans'] += 1
            ct[f"tl_eq_ans_{'correct' if r['correct'] else 'wrong'}"] += 1
        else:
            ct['tl_neq_ans'] += 1
            tag = f"{'correct' if r['correct'] else 'wrong'}_follows_{r['follows']}"
            ct[tag] += 1

    print(f"\n=== {label} ===")
    n = ct['analyzable']
    print(f"Analyzable samples: {n}")
    print(f"  TL = Answer:  {ct['tl_eq_ans']} ({100*ct['tl_eq_ans']/n:.1f}%)")
    print(f"     correct:   {ct['tl_eq_ans_correct']}")
    print(f"     wrong:     {ct['tl_eq_ans_wrong']}")
    print(f"  TL ≠ Answer: {ct['tl_neq_ans']} ({100*ct['tl_neq_ans']/n:.1f}%)")
    nn = ct['tl_neq_ans']
    if nn == 0: return ct
    print(f"\n  Within TL≠Answer (n={nn}):")
    print(f"  {'':<18} {'correct':<10} {'wrong':<10} {'total':<8}")
    for follows in ['TL', 'ANS', 'OTHER']:
        c = ct.get(f'correct_follows_{follows}', 0)
        w = ct.get(f'wrong_follows_{follows}', 0)
        t = c + w
        pct = 100*t/nn if nn else 0
        print(f"  follows {follows:<10} {c:<10} {w:<10} {t:<3} ({pct:.1f}%)")
    return ct


if __name__ == '__main__':
    base = '/home1/irteam/Qwen2Audio-GRPO'
    vm = f'{base}/_DATASETS/Reasoning_v1/metadata/val_metadata.json'
    rv = f'{base}/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json'
    c1 = run(f'{base}/Eval/sft_paper_final_rat_v3/reasoning_val.json/all_results.json', vm, rv, 'SFT v3')
    c2 = run(f'{base}/Eval/grpo_paper_final_rat_v3_jaccard/reasoning_val.json/all_results.json', vm, rv, 'v3+Jaccard')
