"""2-axis 72B judge for DAQA self-consistency (generic prompt: yes/no/count/query).
 R-axis: does the model's <think> timeline support the EMITTED answer? (faithfulness)
 T-axis: does the timeline support the CORRECT (gold) answer?       (audio/grounding)
 E: emitted correctness (from DAQA eval). Mirrors _scripts/judge_2axis.py for TREA.
"""
import json, asyncio, sys, argparse, os
from collections import defaultdict
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import extract_think, judge, MATCH_RULE
from openai import AsyncOpenAI

GP = """You are checking whether a model's audio-event timeline supports a candidate answer.

{match_rule}

Timeline (events the model perceived in the audio, with time spans):
{timeline}

Question: {question}
Candidate answer: {pred}

Using ONLY the timeline, is the candidate answer supported? The question may concern
existence (was there X?), temporal order (before/after X), counting (how many),
comparison (louder/longer/same), or identification (what/which sound). Reason about the
time spans and event labels when relevant. Reply with exactly YES or NO."""

def gp(question, timeline, ans):
    return GP.format(match_rule=MATCH_RULE, timeline=timeline, question=question, pred=ans)

async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    data = json.load(open(a.results))
    if a.limit: data = data[:a.limit]
    samples = []
    for r in data:
        tl = extract_think(r.get('response', ''))
        pred = str(r.get('pred', '')).strip(); gt = str(r.get('gold', '')).strip()
        if not tl or not pred or not gt:
            continue
        samples.append(dict(id=r.get('id'), group=r.get('group'), template=r.get('template'),
                            question=r.get('question', ''), timeline=tl, pred=pred, gt=gt,
                            E=bool(r.get('correct'))))
    async def jR(s): return await judge(client, a.model, gp(s['question'], s['timeline'], s['pred']), sem)
    async def jT(s): return await judge(client, a.model, gp(s['question'], s['timeline'], s['gt']), sem)
    R = await asyncio.gather(*[jR(s) for s in samples])
    T = await asyncio.gather(*[jT(s) for s in samples])
    for s, r, t in zip(samples, R, T): s['R'] = r; s['T'] = t
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    json.dump(samples, open(a.output, 'w'), indent=2, ensure_ascii=False)

    meas = [s for s in samples if s['R'] is not None and s['T'] is not None]
    N = max(len(meas), 1)
    Tin = sum(1 for s in meas if not s['T']) / N * 100
    Rin = sum(1 for s in meas if not s['R']) / N * 100
    print(f"=== {a.label} DAQA 2-axis (n_measurable={len(meas)}/{len(samples)}) ===")
    print(f"  timeline-AUDIO  incon (T) = {Tin:5.1f}%   (consistency {100-Tin:.1f}%)")
    print(f"  timeline-ANSWER incon (R) = {Rin:5.1f}%   (consistency {100-Rin:.1f}%)")
    bg = defaultdict(list)
    for s in meas: bg[s['group']].append(s)
    print("  by group:")
    for g, v in sorted(bg.items()):
        n = len(v)
        ti = sum(1 for s in v if not s['T']) / n * 100
        ri = sum(1 for s in v if not s['R']) / n * 100
        ac = sum(s['E'] for s in v) / n * 100
        print(f"    {g:8s} n={n:5d}  audio-incon {ti:5.1f}%  answer-incon {ri:5.1f}%  acc {ac:5.1f}%")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='trace2020')
    ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct')
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    asyncio.run(main(ap.parse_args()))
