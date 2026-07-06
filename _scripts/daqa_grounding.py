"""DAQA timeline-audio grounding (T-axis) via GT narrative comparison.

For each GT event (onset = cumulative duration of preceding events), find model
timeline segments whose temporal overlap with the GT event span is > THRESH (rough,
not strict tIoU). A 72B LLM then judges whether each temporally-overlapping model
description is the SAME real-world sound event as the GT (source + action). A GT event
is DETECTED iff some overlapping segment is semantically the same. Grounding (T
consistency) = detection rate over GT events; T-inconsistency = 1 - grounding.

R-axis (answer grounded in timeline / faithfulness) is measured separately by the
v2 consistency judge and is NOT recomputed here.
"""
import json, re, asyncio, argparse, os, sys
from collections import defaultdict
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import MATCH_RULE
from openai import AsyncOpenAI

NARR = {n['audio_index']: n for n in
        json.load(open('/home1/irteam/Qwen2Audio-GRPO/_DATASETS/DAQA/daqa-dataset/daqa_test_narratives.json'))['narratives']}
THRESH = 0.5

def parse_tl(resp):
    m = re.search(r'<think>(.*?)</think>', resp or '', re.S); body = m.group(1) if m else (resp or '')
    return [(float(a), float(b), d.strip()) for a, b, d in
            re.findall(r'(\d+\.?\d*)\s*-\s*(\d+\.?\d*)s?\s*:\s*([^\n.]+)', body)]

def gt_tl(g):
    out = []; t = 0.0
    for e in g['events']:
        out.append((t, t + e['duration'], f"{e['source']} {e['action']}")); t += e['duration']
    return out

def ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(b1 - b0, 1e-6)

PROMPT = """Do these two audio-event descriptions refer to the SAME real-world sound source/event?
{match_rule}
Description A (ground truth): {gt}
Description B (model): {pred}
Reply with exactly YES (same source/event) or NO (different)."""

async def judge(client, model, gt, pred, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(model=model,
                messages=[{"role": "user", "content": PROMPT.format(match_rule=MATCH_RULE, gt=gt, pred=pred)}],
                temperature=0.0, max_tokens=4, timeout=60)
            raw = r.choices[0].message.content.strip().upper()
            if 'YES' in raw[:4]: return True
            if 'NO' in raw[:4]:  return False
        except Exception:
            pass
        return None

async def main(a):
    res = json.load(open(a.results))
    if a.limit: res = res[:a.limit]
    samples = []          # per audio: list of GT events, each with its overlapping model descs
    pairset = set()       # unique (gt_label, model_desc) to judge
    for r in res:
        g = NARR.get(r['id'])
        if not g: continue
        ms = parse_tl(r.get('response', '')); gs = gt_tl(g)
        mmax = max([m1 for (m0, m1, m2) in ms], default=0.0)  # model timeline reach
        ev = []
        for (g0, g1, gl) in gs:
            cands = [m2 for (m0, m1, m2) in ms if ov(m0, m1, g0, g1) > THRESH]
            reachable = g0 < mmax  # is this GT event within the part the model processed?
            ev.append((gl, cands, reachable))
            for d in cands: pairset.add((gl, d))
        samples.append(dict(id=r['id'], group=r.get('group'), events=ev))

    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    pairs = list(pairset)
    verdicts = await asyncio.gather(*[judge(client, a.model, gl, d, sem) for gl, d in pairs])
    jmap = {p: v for p, v in zip(pairs, verdicts)}

    # detection per GT event: overlapping AND semantically-same
    # report two scopes: ALL GT events, and REACHABLE (onset within model timeline)
    out = []
    by_all = defaultdict(lambda: [0, 0]); by_reach = defaultdict(lambda: [0, 0])
    A_det = A_tot = R_det = R_tot = 0
    for s in samples:
        det_all = det_r = n_all = n_r = 0
        for (gl, cands, reach) in s['events']:
            hit = bool(any(jmap.get((gl, d)) for d in cands))
            n_all += 1; det_all += int(hit)
            if reach: n_r += 1; det_r += int(hit)
        out.append(dict(id=s['id'], group=s['group'], grounded_all=det_all, n_gt=n_all,
                        grounded_reach=det_r, n_reach=n_r))
        by_all[s['group']][0] += det_all; by_all[s['group']][1] += n_all
        by_reach[s['group']][0] += det_r; by_reach[s['group']][1] += n_r
        A_det += det_all; A_tot += n_all; R_det += det_r; R_tot += n_r
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    json.dump(out, open(a.output, 'w'), indent=2)
    def pct(d, t): return d / max(t, 1) * 100
    print(f"=== {a.label} DAQA T-grounding (overlap>{THRESH} + LLM-semantic, {len(pairs)} pairs) ===")
    print(f"  [ALL GT events]      n={A_tot}  grounding={pct(A_det,A_tot):.1f}%  T-incon={100-pct(A_det,A_tot):.1f}%")
    print(f"  [REACHABLE (onset<model reach)] n={R_tot}  grounding={pct(R_det,R_tot):.1f}%  T-incon={100-pct(R_det,R_tot):.1f}%")
    print("  by group (reachable):")
    for grp in sorted(by_reach):
        d, t = by_reach[grp]; da, ta = by_all[grp]
        print(f"    {grp:10s} reach grounding {pct(d,t):5.1f}% (n={t})  | all {pct(da,ta):5.1f}%")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='m')
    ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct')
    ap.add_argument('--concurrency', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    asyncio.run(main(ap.parse_args()))
