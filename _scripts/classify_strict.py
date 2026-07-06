"""Strict LLM-only classification of wrong R-val samples.

Stricter criteria than before — sub-category variations count as AUDIO_FAIL.
Skip lex match entirely. Use LLM-judge only with explicit fine-grained criteria.
"""
import json, re, os, asyncio, argparse
from openai import AsyncOpenAI
from tqdm import tqdm

JUDGE_PROMPT = """You are evaluating whether an audio model correctly identified the ground-truth (GT) sound event in its predicted timeline.

GT event: {gt}

Model's predicted timeline (sound events the model claims to have heard):
{timeline}

Determine whether the GT event is present in the timeline using STRICT criteria:

YES — accept these:
  * Exact same event (e.g., GT "rooster crowing" vs timeline "Rooster crows")
  * Same event with synonym/plural/case variation (e.g., "keyboard typing" vs "Keyboard typing")
  * Same event described differently but referring to identical acoustic content (e.g., "water drops" vs "Water dripping")

NO — reject these (treat as AUDIO_FAIL):
  * Sub-category variation within same broad class (e.g., GT "engine idling" vs timeline "engine running" → NO; different engine states)
  * Same family, different instance (e.g., "rooster crowing" vs "hen clucking" → NO; both birds but different)
  * Same broad class, different modifier (e.g., "motor vehicle engine idling and vibrating" vs "motor vehicle engine accelerating" → NO)
  * Acoustically related but distinct (e.g., "car engine" vs "airplane engine" → NO)

Answer with ONE WORD: YES or NO."""


def extract_think(r):
    m = re.search(r'<think>(.*?)</think>', r, re.DOTALL)
    return m.group(1) if m else r


async def judge_one(client, model, gt, timeline, sem):
    async with sem:
        prompt = JUDGE_PROMPT.format(gt=gt, timeline=timeline[:1500])
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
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
    data = json.load(open(args.input))
    if isinstance(data, dict): data = data.get('annotation', data)
    wrong = [s for s in data if not s.get('answer_correct', s.get('correct', 0))]
    print(f"Loaded {len(data)} samples, {len(wrong)} wrong", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(args.concurrency)

    tasks = [judge_one(client, args.model, s.get('gt_answer', s.get('correct_text','')),
                       extract_think(s.get('response','')), sem) for s in wrong]
    results = await asyncio.gather(*tasks)

    # Classify
    from collections import defaultdict
    cat = defaultdict(lambda: defaultdict(int))
    out_samples = []
    for s, r in zip(wrong, results):
        sub = s.get('subtask','?')
        is_no_match = (s.get('pred_answer','') == '<no_match>') or (s.get('pred_text','') == '<no_match>')
        cat[sub]['total'] += 1
        if is_no_match:
            cat[sub]['parser'] += 1
            cls = 'PARSER'
        elif r is True:
            cat[sub]['reasoning'] += 1
            cls = 'REASONING'
        elif r is False:
            cat[sub]['audio'] += 1
            cls = 'AUDIO'
        else:
            cat[sub]['llm_failed'] += 1
            cls = 'LLM_FAILED'
        out_samples.append({
            'recipe_id': s.get('recipe_id'),
            'subtask': sub,
            'gt': s.get('gt_answer', s.get('correct_text',''))[:100],
            'pred': s.get('pred_answer', s.get('pred_text','')),
            'llm_in_timeline': r,
            'cls': cls,
            'think': extract_think(s.get('response',''))[:400],
        })

    print(f"\n{'subtask':<22} {'wrong':<7} {'AUDIO':<7} {'REASONING':<11} {'PARSER':<7} {'LLM_FAIL'}")
    for sub, v in cat.items():
        print(f"{sub:<22} {v['total']:<7} {v['audio']:<7} {v['reasoning']:<11} {v['parser']:<7} {v['llm_failed']}")

    total_audio = sum(v['audio'] for v in cat.values())
    total_reasoning = sum(v['reasoning'] for v in cat.values())
    total_parser = sum(v['parser'] for v in cat.values())
    total = sum(v['total'] for v in cat.values())
    print(f"\nTOTAL: AUDIO {total_audio}/{total} ({100*total_audio/total:.1f}%), "
          f"REASONING {total_reasoning}/{total} ({100*total_reasoning/total:.1f}%), "
          f"PARSER {total_parser}/{total} ({100*total_parser/total:.1f}%)")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({
        'per_subtask': {k: dict(v) for k, v in cat.items()},
        'samples': out_samples,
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
