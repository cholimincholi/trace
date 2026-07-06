"""Find samples where SFT(GRA) failure got fixed after GRPO(TCRR), split into:
  (1) INCONSISTENT_ANSWER fixed: SFT self-inconsistent (judge=False) -> GRPO consistent (True)
  (2) TIMELINE_GROUNDING fixed : SFT self-consistent but WRONG (judge=True, correct=False)
                                 -> GRPO correct=True  (timeline re-grounded the audio)
Join SFT<->GRPO by (subtask, id). Judge labels pulled from LLM-judge consistency json
by (subtask, question, pred, timeline) key.
"""
import json, re

BASE = '/home1/irteam/Qwen2Audio-GRPO/Eval'

def extract_think(resp):
    m = re.search(r'<think>(.*?)</think>', resp, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r'<think>(.*)', resp, re.DOTALL)
    return m.group(1).strip() if m else ""

def load_judge(path):
    d = json.load(open(path))['samples']
    jm = {}
    for s in d:
        if s.get('judge') is None: continue
        jm[(s['subtask'], s['question'], str(s['pred']), s['timeline'])] = s['judge']
    return jm

def load_results(model_dir):
    out = {}
    for sub in ['order', 'count', 'duration']:
        d = json.load(open(f'{model_dir}/trea/{sub}_results.json'))
        for r in d:
            out[(sub, r['id'])] = dict(r, timeline=extract_think(r['response']))
    return out

def attach(results, jg):
    for (sub, rid), r in results.items():
        r['judge'] = jg.get((sub, r['question'], str(r['pred_text']), r['timeline']))

jg_sft  = load_judge(f'{BASE}/_consistency_llm/trea_v4_gra.json')
jg_grpo = load_judge(f'{BASE}/_consistency_llm/trea_v4_tcrr.json')
sft  = load_results(f'{BASE}/sft_paper_final_rat_v4')
grpo = load_results(f'{BASE}/grpo_paper_final_rat_v4_jaccard')
attach(sft, jg_sft); attach(grpo, jg_grpo)

inconsistent_fixed = []   # SFT inconsistent+wrong -> GRPO consistent+correct
grounding_fixed    = []   # SFT consistent but wrong (TL mis-grounds) -> GRPO correct
for key, s in sft.items():
    g = grpo.get(key)
    if not g: continue
    if (s['judge'] is False and s['correct'] is False
            and g['judge'] is True and g['correct'] is True):
        inconsistent_fixed.append((key, s, g))
    if s['judge'] is True and s['correct'] is False and g['correct'] is True and g['judge'] is True:
        grounding_fixed.append((key, s, g))

# variety: prefer mixing subtasks
def by_sub(lst):
    from collections import Counter
    return dict(Counter(k[0] for k,_,_ in lst))
print(f"INCONSISTENT_ANSWER fixed: {len(inconsistent_fixed)}  {by_sub(inconsistent_fixed)}")
print(f"TIMELINE_GROUNDING fixed : {len(grounding_fixed)}  {by_sub(grounding_fixed)}")

def show(tag, lst, n=8):
    print(f"\n{'='*70}\n{tag}\n{'='*70}")
    for key, s, g in lst[:n]:
        print(f"\n--- [{key[0]}/id={key[1]}] correct={s['correct_text']!r}")
        print(f"  Q: {s['question']}")
        print(f"  choices: {s['choices']}")
        print(f"  SFT  pred={s['pred_text']!r} correct={s['correct']} judge={s['judge']}")
        print(f"       TL: {s['timeline']}")
        print(f"  GRPO pred={g['pred_text']!r} correct={g['correct']} judge={g['judge']}")
        print(f"       TL: {g['timeline']}")

show("INCONSISTENT_ANSWER  (SFT answer != own timeline -> GRPO fixed)", inconsistent_fixed)
show("TIMELINE_GROUNDING   (SFT timeline wrong vs audio -> GRPO re-grounded)", grounding_fixed)
