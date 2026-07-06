"""Unified 2-axis consistency judge (v2) for BOTH TREA and DAQA.

Criterion (same for all benchmarks):
  Judge consistency ONLY on what a timestamp-caption timeline can represent:
  which events occur, their order, their counts, and their time spans (durations).
  - CONSISTENT if the events referenced by the question are present (or correctly
    absent) AND the answer does not contradict the timeline's order/count/duration.
  - If the question depends on an attribute the timeline does NOT encode
    (e.g. loudness/pitch) and the referenced events are present, treat as CONSISTENT
    (do not penalize for the unrepresentable attribute).
  - INCONSISTENT only if the timeline directly contradicts the answer on something
    it represents.
 R-axis: timeline vs EMITTED answer (faithfulness).  T-axis: timeline vs GOLD (grounding).
"""
import json, asyncio, sys, argparse, os, re
from collections import defaultdict
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import extract_think, MATCH_RULE
from openai import AsyncOpenAI

GP = """You are checking whether a model's audio-event timeline is CONSISTENT with a candidate answer to a question about the audio.

{match_rule}

Timeline (events the model perceived in the audio, each with a time span):
{timeline}

Question: {question}
Candidate answer: {pred}

Judge consistency based ONLY on what the timeline can represent: which sound events occur, their order, their counts, and their time spans (durations).
- CONSISTENT if the sound events referenced by the question are present (or correctly absent) in the timeline AND the candidate answer does not contradict the timeline's event order, counts, or durations.
- If the question depends on an attribute the timeline does NOT encode (such as loudness or pitch), and the referenced events are present in the timeline, treat it as CONSISTENT (do not penalize for the missing attribute).
- INCONSISTENT only if the timeline directly contradicts the candidate answer on something it actually represents (e.g., the answer asserts an order, count, or presence the timeline does not show).

Reply with exactly one word: YES (consistent) or NO (inconsistent)."""

async def judge(client, model, prompt, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(model=model,
                messages=[{"role": "user", "content": prompt}], temperature=0.0, max_tokens=4, timeout=60)
            raw = r.choices[0].message.content.strip().upper()
            if 'YES' in raw[:4]: return True
            if 'NO' in raw[:4]:  return False
        except Exception:
            pass
        return None

def prompt(question, timeline, ans):
    return GP.format(match_rule=MATCH_RULE, timeline=timeline, question=question, pred=ans)

def get(x, *keys):
    for k in keys:
        if k in x and x[k] not in (None, ""): return x[k]
    return None

async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    data = json.load(open(a.input))
    data = data['samples'] if isinstance(data, dict) and 'samples' in data else data
    if a.limit: data = data[:a.limit]
    S = []
    for r in data:
        tl = get(r, 'timeline') or extract_think(get(r, 'response') or '')
        pred = str(get(r, 'pred', 'pred_text') or '').strip()
        gt = str(get(r, 'gt', 'gold', 'correct_text') or '').strip()
        if not tl or not pred or not gt or pred == '<no_match>':
            continue
        E = r['E'] if 'E' in r else bool(r.get('correct'))
        grp = get(r, 'group', 'subtask') or '?'
        S.append(dict(id=r.get('id'), group=grp, template=r.get('template'),
                      question=get(r, 'question') or '', timeline=tl, pred=pred, gt=gt, E=bool(E)))
    R = await asyncio.gather(*[judge(client, a.model, prompt(s['question'], s['timeline'], s['pred']), sem) for s in S])
    T = await asyncio.gather(*[judge(client, a.model, prompt(s['question'], s['timeline'], s['gt']), sem) for s in S])
    for s, r, t in zip(S, R, T): s['R'] = r; s['T'] = t
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    json.dump(S, open(a.output, 'w'), indent=2, ensure_ascii=False)
    meas = [s for s in S if s['R'] is not None and s['T'] is not None]
    n = max(len(meas), 1)
    Tin = sum(1 for s in meas if not s['T'])/n*100
    Rin = sum(1 for s in meas if not s['R'])/n*100
    print(f"=== {a.label} v2 (n_measurable={len(meas)}/{len(S)}) ===")
    print(f"  timeline-AUDIO  incon (T) = {Tin:5.1f}%   timeline-ANSWER incon (R) = {Rin:5.1f}%   acc={sum(s['E'] for s in meas)/n*100:.1f}")
    bg = defaultdict(list)
    for s in meas: bg[s['group']].append(s)
    for g, v in sorted(bg.items()):
        m = len(v)
        print(f"    {g:10s} n={m:5d}  T {sum(1 for s in v if not s['T'])/m*100:5.1f}%  R {sum(1 for s in v if not s['R'])/m*100:5.1f}%  acc {sum(s['E'] for s in v)/m*100:5.1f}%")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='m'); ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct'); ap.add_argument('--concurrency', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    asyncio.run(main(ap.parse_args()))
