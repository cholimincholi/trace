"""2-axis 72B judge on TEC-val (AudioCapsConcat_Val, MCQ format).
Reads an eval_reasoning_val.py output dir (all_results.json) + joins the question
Q from the val source by recipe_id, then runs the SAME 72B consistency judge as
TREA, twice per sample:
  R-axis: does the model's <think> timeline support its EMITTED answer (pred)?  -> reasoning faithfulness
  T-axis: does the model's <think> timeline support the CORRECT answer  (gt)?   -> timeline/audio grounding
Reports per-subtask T/R consistency and the inconsistency rates (1 - consistency).
'presence' has no timeline-derivable rule in build_prompt and is skipped.
"""
import json, asyncio, argparse, sys
from collections import defaultdict
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import extract_think, build_prompt, judge
from openai import AsyncOpenAI

# map TEC-val subtask names -> build_prompt subtask keys
SUBMAP = {
    'ordering': 'ordering', 'order': 'ordering',
    'duration': 'duration',
    'position': 'position',
    'counting_instance': 'counting_instance',
    'counting_distinct': 'counting_distinct',
    # 'presence' -> no rule, skipped
}

async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)

    src = json.load(open(a.val_src)); src = src.get('annotation', src) if isinstance(src, dict) else src
    qmap = {s['recipe_id']: s.get('Q', '') for s in src}

    res = json.load(open(f"{a.eval_dir}/all_results.json"))
    samples = []
    for r in res:
        sub = SUBMAP.get(r.get('subtask', ''))
        if sub is None:
            continue
        pred = str(r.get('pred_answer', '')).strip()
        gt = str(r.get('gt_answer', '')).strip()
        tl = extract_think(r.get('response', ''))
        q = qmap.get(r.get('recipe_id'), '')
        if not pred or pred == '<no_match>' or not gt or not tl or not q:
            continue
        samples.append(dict(rid=r.get('recipe_id'), subtask=sub, question=q,
                            timeline=tl, pred=pred, gt=gt,
                            E=str(r.get('answer_correct')) in ('1', 'True', 'true')))

    async def jx(s, ans):
        p = build_prompt(s['subtask'], s['question'], s['timeline'], ans)
        return await judge(client, a.model, p, sem) if p else None

    R = await asyncio.gather(*[jx(s, s['pred']) for s in samples])
    T = await asyncio.gather(*[jx(s, s['gt']) for s in samples])
    for s, r, t in zip(samples, R, T):
        s['R'] = r; s['T'] = t

    json.dump(samples, open(a.output, 'w'), indent=2, ensure_ascii=False)

    # per-subtask + overall consistency and inconsistency
    byT = defaultdict(lambda: [0, 0]); byR = defaultdict(lambda: [0, 0])
    for s in samples:
        if s['T'] is not None:
            byT[s['subtask']][1] += 1; byT[s['subtask']][0] += int(s['T'])
        if s['R'] is not None:
            byR[s['subtask']][1] += 1; byR[s['subtask']][0] += int(s['R'])
    print(f"\n=== {a.label} : timeline consistency / inconsistency (judged) ===")
    print(f"{'subtask':<20} {'T-cons':>8} {'audio-incon':>12} {'R-cons':>8} {'reason-incon':>13}")
    tT = [0, 0]; tR = [0, 0]
    for sub in sorted(set(list(byT) + list(byR))):
        ct, nt = byT[sub]; cr, nr = byR[sub]
        tT[0] += ct; tT[1] += nt; tR[0] += cr; tR[1] += nr
        Tc = 100*ct/nt if nt else 0; Rc = 100*cr/nr if nr else 0
        print(f"{sub:<20} {Tc:7.1f}% {100-Tc:11.1f}% {Rc:7.1f}% {100-Rc:12.1f}%")
    Tc = 100*tT[0]/tT[1]; Rc = 100*tR[0]/tR[1]
    print(f"{'OVERALL':<20} {Tc:7.1f}% {100-Tc:11.1f}% {Rc:7.1f}% {100-Rc:12.1f}%")
    print(f"(n_judged T={tT[1]} R={tR[1]})")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_dir', required=True)
    ap.add_argument('--val_src', default='/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json')
    ap.add_argument('--output', required=True)
    ap.add_argument('--label', default='model')
    ap.add_argument('--base_url', default='http://localhost:8002/v1')
    ap.add_argument('--model', default='Qwen2.5-72B-Instruct')
    ap.add_argument('--concurrency', type=int, default=24)
    asyncio.run(main(ap.parse_args()))
