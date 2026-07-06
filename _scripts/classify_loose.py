"""Loose LLM-judge: sub-category variations within same broad family count as YES.

Then output audio-fail samples for human (Claude) review of false positives.
"""
import json, re, os, asyncio, argparse
from openai import AsyncOpenAI
from tqdm import tqdm

JUDGE_PROMPT = """You are evaluating whether an audio model identified the ground-truth (GT) sound event in its predicted timeline.

GT event: {gt}

Model's predicted timeline (sound events the model claims to have heard):
{timeline}

Determine YES/NO with LOOSE criteria — accept any reasonable match:

YES — accept these:
  * Exact same event
  * Synonym/paraphrase/case variation ("keyboard typing" == "Keyboard typing")
  * Same broad class with slight variation in modifier ("engine idling" vs "engine running" → YES; both engine sounds)
  * Same acoustic content described differently ("water drops" vs "Water dripping" → YES)
  * Multi-component GT with at least one core component present ("rain + thunder" vs "rain pouring" → YES; rain present)

NO — reject only these:
  * Different acoustic family ("rooster" vs "hen" → NO; both birds but distinct calls)
  * Completely different class ("dog barking" vs "explosion" → NO)
  * GT mentioned class entirely absent from timeline

Answer with ONE WORD: YES or NO."""

def extract_think(r):
    m = re.search(r'<think>(.*?)</think>', r, re.DOTALL)
    return m.group(1) if m else r

async def judge(client, model, gt, timeline, sem):
    async with sem:
        prompt = JUDGE_PROMPT.format(gt=gt, timeline=timeline[:1500])
        try:
            resp = await client.chat.completions.create(
                model=model, messages=[{"role":"user","content":prompt}],
                temperature=0.0, max_tokens=4, timeout=60)
            raw = resp.choices[0].message.content.strip().upper()
            if 'YES' in raw[:4]: return True
            if 'NO' in raw[:4]: return False
            return None
        except: return None

async def main(args):
    data = json.load(open(args.input))
    if isinstance(data, dict): data = data.get('annotation', data)
    wrong = [s for s in data if not s.get('answer_correct', s.get('correct', 0))]
    print(f"wrong: {len(wrong)}")

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(args.concurrency)
    tasks = [judge(client, args.model,
                   s.get('gt_answer', s.get('correct_text','')),
                   extract_think(s.get('response','')), sem) for s in wrong]
    results = await asyncio.gather(*tasks)

    from collections import defaultdict
    cat = defaultdict(lambda: defaultdict(int))
    out=[]
    for s, r in zip(wrong, results):
        sub = s.get('subtask','?')
        is_no_match = (s.get('pred_answer','')=='<no_match>') or (s.get('pred_text','')=='<no_match>')
        cat[sub]['total'] += 1
        if is_no_match:
            cls='PARSER'; cat[sub]['parser']+=1
        elif r is True:
            cls='REASONING'; cat[sub]['reasoning']+=1
        elif r is False:
            cls='AUDIO'; cat[sub]['audio']+=1
        else:
            cls='LLM_FAIL'; cat[sub]['llm_fail']+=1
        out.append({
            'recipe_id': s.get('recipe_id'),
            'subtask': sub,
            'gt': s.get('gt_answer', s.get('correct_text',''))[:140],
            'pred': s.get('pred_answer', s.get('pred_text',''))[:80],
            'cls': cls,
            'llm_yes': r,
            'think': extract_think(s.get('response',''))[:500],
        })

    print(f"\n{'subtask':<22} {'wrong':<7} {'AUDIO':<7} {'REASONING':<11} {'PARSER':<7} {'LLM_FAIL'}")
    tot=defaultdict(int)
    for sub,v in cat.items():
        print(f"{sub:<22} {v['total']:<7} {v['audio']:<7} {v['reasoning']:<11} {v['parser']:<7} {v.get('llm_fail',0)}")
        for k in ['audio','reasoning','parser','llm_fail','total']: tot[k]+=v.get(k,0)
    print(f"TOTAL: AUDIO {tot['audio']}/{tot['total']} ({100*tot['audio']/tot['total']:.1f}%), "
          f"REASONING {tot['reasoning']}/{tot['total']} ({100*tot['reasoning']/tot['total']:.1f}%)")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({'samples': out, 'per_subtask': {k:dict(v) for k,v in cat.items()}},
              open(args.output,'w'), indent=2)
    print(f"Saved → {args.output}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--base_url', default='http://localhost:8002/v1')
    p.add_argument('--model', default='Qwen2.5-72B-Instruct')
    p.add_argument('--concurrency', type=int, default=8)
    args = p.parse_args()
    asyncio.run(main(args))
