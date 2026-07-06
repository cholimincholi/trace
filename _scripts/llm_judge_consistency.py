"""LLM-judge (Qwen2.5-72B) answer-timeline consistency, per subtask.

Self-consistency: does the model's OWN generated timeline (in <think>) support
the answer the model emitted (<answer>)? Judged semantically by 72B, avoiding
the stem-cluster / lex-match limitations of rule-based checks.

Matching rule (shared): two descriptions match if they refer to the SAME
real-world sound source/event, even if worded differently
  - MATCH: "engine revving" ~ "motor accelerating"; "a man speaks" ~ "male voice";
           "dog barking" ~ "dog vocalizing"; "water dripping" ~ "water drops"
  - NO MATCH: different sources, e.g. "rooster" vs "hen", "car horn" vs "siren",
              "dog barking" vs "cat meowing"

Usage:
  python llm_judge_consistency.py --trea_dir <dir> --output <json>
       [--base_url http://localhost:8002/v1] [--concurrency 16]
  python llm_judge_consistency.py --tec_val <all_results.json> --output <json>  (TEC-val mode)
"""
import argparse, json, re, os, asyncio
from collections import defaultdict
from openai import AsyncOpenAI

MATCH_RULE = (
    "Two sound descriptions MATCH if they refer to the same real-world sound "
    "source or event, even if worded differently (e.g., 'engine revving' matches "
    "'motor accelerating'; 'a man speaks' matches 'male voice'; 'water dripping' "
    "matches 'water drops'). They DO NOT MATCH if they are different sources "
    "(e.g., 'rooster' vs 'hen'; 'car horn' vs 'siren'; 'dog barking' vs 'cat meowing')."
)

PROMPTS = {
"order": """You check whether a model's answer is consistent with its OWN generated timeline.

Question (asks the sound immediately {dir} the event "{anchor}"):
{question}

Model's timeline (sound events with timestamps, in order):
{timeline}

Model's answer: "{pred}"

Instruction:
1. In the timeline, locate the segment describing "{anchor}".
2. Take the segment immediately {dir} it in time order.
3. {match_rule}
Does that neighboring segment match the model's answer "{pred}"?

Answer with ONE word: YES or NO.""",

"count_distinct": """You check whether a model's answer is consistent with its OWN generated timeline.

Question (asks the number of DISTINCT sound categories):
{question}

Model's timeline:
{timeline}

Model's answer (a number): {pred}

Instruction:
Count the distinct sound categories present in the timeline. Merge repeats and
synonyms of the same source into one category. {match_rule}
Does the number of distinct categories equal {pred}?

Answer with ONE word: YES or NO.""",

"count_instance": """You check whether a model's answer is consistent with its OWN generated timeline.

Question (asks how many times "{target}" occurs):
{question}

Model's timeline:
{timeline}

Model's answer (a number): {pred}

Instruction:
Count how many timeline segments describe the sound "{target}". {match_rule}
Does that count equal {pred}?

Answer with ONE word: YES or NO.""",

"duration": """You check whether a model's answer is consistent with its OWN generated timeline.

Question (asks the {ext} event):
{question}

Model's timeline (each segment has start-end timestamps):
{timeline}

Model's answer: "{pred}"

Instruction:
1. For each segment compute its duration = end - start.
2. Find the segment with the {ext} duration.
3. {match_rule}
Does that {ext}-duration segment match the model's answer "{pred}"?

Answer with ONE word: YES or NO.""",

"position": """You check whether a model's answer is consistent with its OWN generated timeline.

Question (asks the {ord_word} sound event):
{question}

Model's timeline (sound events with timestamps):
{timeline}

Model's answer: "{pred}"

Instruction:
1. Sort the timeline segments by start time.
2. Take the {ord_word} segment.
3. {match_rule}
Does that segment match the model's answer "{pred}"?

Answer with ONE word: YES or NO.""",
}

def extract_think(resp):
    m = re.search(r'<think>(.*?)</think>', resp, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r'<think>(.*)', resp, re.DOTALL)
    return m.group(1).strip() if m else ""

def build_prompt(subtask, question, timeline, pred):
    q = question or ""
    if subtask in ('order', 'ordering'):
        dir_ = 'after' if re.search(r'\b(after|follow)\b', q, re.I) else 'before'
        am = re.search(r"'([^']+)'", q)
        anchor = am.group(1) if am else (re.search(r'(?:after|before)\s+(.+?)\??$', q, re.I).group(1) if re.search(r'(?:after|before)\s+(.+?)\??$', q, re.I) else "the anchor event")
        return PROMPTS['order'].format(dir=dir_, anchor=anchor, question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    if subtask in ('count','counting'):
        if re.search(r'distinct|different|unique|categor|types|sources', q, re.I):
            return PROMPTS['count_distinct'].format(question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
        tm = re.search(r"'([^']+)'", q)
        target = tm.group(1) if tm else "the queried sound"
        return PROMPTS['count_instance'].format(target=target, question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    if subtask == 'counting_distinct':
        return PROMPTS['count_distinct'].format(question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    if subtask == 'counting_instance':
        tm = re.search(r"'([^']+)'", q)
        target = tm.group(1) if tm else "the queried sound"
        return PROMPTS['count_instance'].format(target=target, question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    if subtask == 'duration':
        ext = 'shortest' if re.search(r'short|smallest|brief|least|minim', q, re.I) else 'longest'
        return PROMPTS['duration'].format(ext=ext, question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    if subtask in ('position','nth'):
        m = re.search(r'\b(first|second|third|fourth|fifth|last)\b', q, re.I)
        ow = m.group(1) if m else "specified-position"
        return PROMPTS['position'].format(ord_word=ow, question=q, timeline=timeline, pred=pred, match_rule=MATCH_RULE)
    return None

async def judge(client, model, prompt, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(model=model,
                messages=[{"role":"user","content":prompt}], temperature=0.0, max_tokens=4, timeout=60)
            raw = r.choices[0].message.content.strip().upper()
            if 'YES' in raw[:4]: return True
            if 'NO' in raw[:4]: return False
        except: pass
        return None

async def run_samples(samples, client, model, conc):
    sem = asyncio.Semaphore(conc)
    tasks=[]
    meta=[]
    for s in samples:
        sub = s['subtask']; q = s['question']; pred = s['pred']; tl = s['timeline']
        if pred == '<no_match>' or not tl:
            continue
        p = build_prompt(sub, q, tl, pred)
        if p is None: continue
        tasks.append(judge(client, model, p, sem))
        meta.append(s)
    results = await asyncio.gather(*tasks)
    return meta, results

def load_trea(trea_dir):
    out=[]
    for sub in ['order','count','duration']:
        d = json.load(open(f'{trea_dir}/{sub}_results.json'))
        for r in d:
            out.append({'subtask': sub, 'question': r.get('question',''),
                        'pred': r.get('pred_text',''), 'timeline': extract_think(r.get('response','')),
                        'correct': r.get('correct', False)})
    return out

async def main(args):
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120.0)
    if args.trea_dir:
        samples = load_trea(args.trea_dir)
    else:
        d = json.load(open(args.tec_val))
        d = d.get('annotation', d) if isinstance(d, dict) else d
        # need Q + subtask; join from val source
        rv = json.load(open(args.rval_src)); rv = rv.get('annotation', rv)
        qmap = {s['recipe_id']: s.get('Q','') for s in rv}
        samples=[]
        for s in d:
            samples.append({'subtask': s.get('subtask',''), 'question': qmap.get(s.get('recipe_id'),''),
                            'pred': s.get('pred_answer',''), 'timeline': extract_think(s.get('response','')),
                            'correct': s.get('answer_correct',0)})
    meta, results = await run_samples(samples, client, args.model, args.concurrency)
    by=defaultdict(lambda:[0,0])
    for s,r in zip(meta,results):
        if r is None: continue
        by[s['subtask']][1]+=1
        if r: by[s['subtask']][0]+=1
    print(f"\n=== {args.label} ===")
    tot=[0,0]
    for sub,(c,n) in sorted(by.items()):
        print(f"  {sub:<18} {100*c/n:5.1f}% ({c}/{n})")
        tot[0]+=c; tot[1]+=n
    print(f"  {'OVERALL':<18} {100*tot[0]/tot[1]:5.1f}% ({tot[0]}/{tot[1]})")
    json.dump({'by_subtask':{k:v for k,v in by.items()},
               'samples':[{**s,'judge':r} for s,r in zip(meta,results)]},
              open(args.output,'w'), indent=2, ensure_ascii=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--trea_dir'); ap.add_argument('--tec_val'); ap.add_argument('--rval_src',
        default='/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json')
    ap.add_argument('--output', required=True)
    ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct')
    ap.add_argument('--label', default='model'); ap.add_argument('--concurrency', type=int, default=16)
    asyncio.run(main(ap.parse_args()))
