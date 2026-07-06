"""Classify R-val wrong samples per subtask.

Failure types:
  AUDIO_FAIL: GT event not in model's timeline (acoustically distinct)
  REASONING_FAIL: GT in timeline but model picked wrong segment / count
  PARSER_FAIL: pred_text == '<no_match>'

For each sample, runs both:
  Lex match (deterministic, lemma-aware token overlap)
  LLM-judge (Qwen2.5-72B asking acoustic-class equivalence)

Agreement → confident classification.
Disagreement → list for human review.
"""
import json, re, os, asyncio, argparse
from collections import defaultdict
from openai import AsyncOpenAI
from tqdm import tqdm

# ---- Lex matching (same as eval_trea fix) ----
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

def extract_think(r):
    m=re.search(r'<think>(.*?)</think>',r,re.DOTALL); return m.group(1) if m else r

# ---- LLM judge ----
JUDGE_PROMPT = """You are evaluating whether an audio model identified a target sound event in its predicted timeline.

Target event (ground truth): {gt}

Model's predicted timeline (sound events the model claims are in the audio):
{timeline}

Does the model's timeline contain the target event by EXACT name, SYNONYM, or the SAME acoustic class?

Rules:
- Treat acoustically distinct but related sounds as NO. Examples:
  * "rooster" vs "hen": NO (different bird sounds)
  * "car engine" vs "airplane engine": NO (different vehicles)
  * "dog barking" vs "cat meowing": NO
- Treat same sound class (singular/plural, descriptive variants) as YES. Examples:
  * "rooster" vs "rooster crowing": YES
  * "Keyboard typing" vs "keyboard_typing": YES
  * "water drops" vs "water dripping": YES

Answer with ONE WORD: YES or NO."""

async def llm_judge(client, model, gt, timeline, sem):
    async with sem:
        prompt = JUDGE_PROMPT.format(gt=gt, timeline=timeline[:1500])
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role":"user","content":prompt}],
                temperature=0.0,
                max_tokens=4,
                timeout=60,
            )
            raw = resp.choices[0].message.content.strip().upper()
            if 'YES' in raw[:4]: return True
            if 'NO' in raw[:4]: return False
            return None
        except Exception as e:
            return None


async def main(args):
    # Load R-val results
    data = json.load(open(args.input))
    if isinstance(data, dict): data = data.get('annotation', data)
    wrong = [s for s in data if not s.get('answer_correct', s.get('correct', 0))]
    print(f"Loaded {len(data)} samples, {len(wrong)} wrong", flush=True)

    # Lex pass
    for s in wrong:
        th = extract_think(s.get('response',''))
        gt = s.get('gt_answer', s.get('correct_text',''))
        s['_think'] = th
        s['_gt'] = gt
        s['_lex_gt_in_timeline'] = bool(toks(gt) & toks(th))

    # LLM-judge async (only on wrong, ~140 samples)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(args.concurrency)
    tasks = [llm_judge(client, args.model, s['_gt'], s['_think'], sem) for s in wrong]
    results = []
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="LLM-judge"):
        results.append(await fut)
    # async results aren't in order with as_completed, so re-run sequential or use gather
    # gather preserves order:
    results = await asyncio.gather(*[llm_judge(client, args.model, s['_gt'], s['_think'], sem) for s in wrong])
    for s, r in zip(wrong, results):
        s['_llm_gt_in_timeline'] = r

    # Classify
    cat = defaultdict(lambda: defaultdict(int))
    disagreements = []
    for s in wrong:
        sub = s.get('subtask','?')
        is_no_match = (s.get('pred_answer','') == '<no_match>') or (s.get('pred_text','') == '<no_match>')
        lex = s['_lex_gt_in_timeline']
        llm = s['_llm_gt_in_timeline']
        cat[sub]['total'] += 1
        if is_no_match:
            cat[sub]['parser'] += 1
            cls = 'PARSER'
        elif lex and llm:
            cat[sub]['reasoning_confident'] += 1
            cls = 'REASONING'
        elif (not lex) and (llm is False):
            cat[sub]['audio_confident'] += 1
            cls = 'AUDIO'
        else:
            cat[sub]['disagree'] += 1
            cls = 'DISAGREE'
            disagreements.append({
                'recipe_id': s.get('recipe_id'),
                'subtask': sub,
                'gt': s['_gt'][:80],
                'pred': s.get('pred_answer', s.get('pred_text','')),
                'lex': lex, 'llm': llm,
                'think': s['_think'][:300]
            })
        s['_class'] = cls

    print("\n=== Per-subtask breakdown (confident) ===")
    print(f"{'subtask':<22} {'wrong':<7} {'AUDIO':<9} {'REASONING':<11} {'PARSER':<9} {'DISAGREE'}")
    for sub, v in cat.items():
        print(f"{sub:<22} {v['total']:<7} {v['audio_confident']:<9} {v['reasoning_confident']:<11} {v['parser']:<9} {v['disagree']}")

    print(f"\n=== Total disagreements: {len(disagreements)} ===")
    print("(Run human review on these; saving to disagreements.json)")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({
        'per_subtask': {k:dict(v) for k,v in cat.items()},
        'disagreements': disagreements,
        'samples': [{k:v for k,v in s.items() if not k.startswith('_')} | {
            'cls': s['_class'], 'lex_gt_in_tl': s['_lex_gt_in_timeline'], 'llm_gt_in_tl': s['_llm_gt_in_timeline']
        } for s in wrong]
    }, open(args.output, 'w'), indent=2)
    print(f"\nSaved → {args.output}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--base_url', default='http://localhost:8001/v1')
    p.add_argument('--model', default='Qwen2.5-72B-Instruct')
    p.add_argument('--concurrency', type=int, default=8)
    args = p.parse_args()
    asyncio.run(main(args))
