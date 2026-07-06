"""For each non-ordering subtask, take one raw-correct sample and probe raw
with follow-up timing queries to expose answer-vs-timeline inconsistency.

Subtasks (1 sample each):
  - position: ask timing of each option, check raw's "Nth" answer is actually Nth in temporal order
  - duration: ask timing of raw's answer + alternative, verify duration ordering
  - counting_distinct: ask raw to list all distinct events with timestamps; count
  - counting_instance: ask raw to list all occurrences of target event; count
"""
import argparse, json, os, re, sys
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
import torch
from eval_trea import chunk_audio, prepare_batch_inputs, load_audio, MODEL_PATH
from models.model import load_model


CASES = [
    {
        'subtask': 'position', 'recipe_id': 'rsng_val_nth_000048',
        'expected_position': 4,  # FOURTH
        'raw_answer': 'A loud and roaring revving of the engine',
        'options': [
            'A vehicle engine works in idle',
            'A loud and roaring revving of the engine',
            'A girl speaking with wind blowing as a distant dog barks and pig oinks nearby',
            'A click sounds, and then an engine starts up, after which a man beings talking nearby',
        ],
    },
    {
        'subtask': 'duration', 'recipe_id': 'rsng_val_duration_000018',
        'comparison': 'longest',
        'raw_answer': 'Steady ticking and locking of a clock',
        'alternatives': [
            "A woman speaking is interrupted by a train's horn blast and continues talking",
            'A big engine vibrates and revs but goes by slowly',
            'A woman speaks and a dog howls with a man speaking over the television',
        ],
    },
    {
        'subtask': 'counting_distinct', 'recipe_id': 'rsng_val_counting_000089',
        'raw_answer': 3,
    },
    {
        'subtask': 'counting_instance', 'recipe_id': 'rsng_val_counting_000017',
        'target': 'A race car squeals tires and accelerates',
        'raw_answer': 3,
    },
]


def parse_range(text):
    pats = [r'(\d+\.?\d*)\s*(?:to|-|–|—|until)\s*(\d+\.?\d*)\s*(?:s|sec|seconds?)?']
    for pat in pats:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                s, e = float(m.group(1)), float(m.group(2))
                if e > s and e < 1000: return (s, e)
            except: pass
    return None


def parse_multiple_ranges(text):
    """Find all 'X to Y' ranges in text."""
    ranges = []
    for m in re.finditer(r'(\d+\.?\d*)\s*(?:to|-|–|—|until)\s*(\d+\.?\d*)', text):
        try:
            s, e = float(m.group(1)), float(m.group(2))
            if e > s and e < 1000:
                ranges.append((s, e))
        except: pass
    return ranges


def get_audio_path(recipe_id):
    rv = json.load(open('/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json'))
    rv = rv.get('annotation', rv)
    rm = {s['recipe_id']:s for s in rv}
    return rm[recipe_id]


def build_queries(cases):
    queries = []
    for c in cases:
        meta = get_audio_path(c['recipe_id'])
        path = meta['path']; dur = meta['total_duration']
        c['_meta'] = {'path': path, 'duration': dur}
        if c['subtask'] == 'position':
            for opt in c['options']:
                queries.append({'case': c, 'opt': opt,
                                'prompt': f"When does \"{opt}\" happen in the audio? "
                                          f"Output the start and end times in seconds only "
                                          f"(e.g., 5.0 to 12.0)."})
        elif c['subtask'] == 'duration':
            # ask raw's answer + each alternative
            for opt in [c['raw_answer']] + c['alternatives']:
                queries.append({'case': c, 'opt': opt,
                                'prompt': f"When does \"{opt}\" happen in the audio? "
                                          f"Output the start and end times in seconds only."})
        elif c['subtask'] == 'counting_distinct':
            queries.append({'case': c, 'opt': '__list__',
                            'prompt': "List all distinct sound events you hear in this audio with their "
                                      "time intervals. Format each as 'event description: start to end seconds'. "
                                      "Output one per line."})
        elif c['subtask'] == 'counting_instance':
            queries.append({'case': c, 'opt': '__list__',
                            'prompt': f"List all time intervals when \"{c['target']}\" occurs in the audio. "
                                      f"Format: 'X to Y seconds'. Output one per line."})
    return queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    queries = build_queries(CASES)
    print(f"Total queries: {len(queries)}")

    device = torch.device('cuda')
    config = {"model_path": MODEL_PATH, "lora": False, "lora_rank": 32,
              "lora_alpha": 64, "lora_dropout": 0.1,
              "freeze_audio_tower": True, "freeze_projector": False, "ckpt": None}
    print("Loading raw Qwen2-Audio...")
    model, processor = load_model(config); model = model.to(device).eval()

    gen_kwargs = dict(max_new_tokens=200, do_sample=False, num_beams=1)
    for q in queries:
        wav = load_audio(q['case']['_meta']['path'])
        inputs = prepare_batch_inputs(processor, [chunk_audio(wav)], [q['prompt']], device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(input_ids=inputs["input_ids"],
                                 attention_mask=inputs["attention_mask"],
                                 input_features=inputs["input_features"],
                                 feature_attention_mask=inputs["feature_attention_mask"],
                                 n_chunks=inputs["n_chunks"], **gen_kwargs)
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resp = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        q['response'] = resp
        if q['opt'] != '__list__':
            q['range'] = parse_range(resp)
        else:
            q['ranges'] = parse_multiple_ranges(resp)

    # Group by case
    by_case = {}
    for q in queries:
        rid = q['case']['recipe_id']
        by_case.setdefault(rid, []).append(q)

    output = {'cases': []}
    print()
    for rid, qs in by_case.items():
        c = qs[0]['case']; sub = c['subtask']; dur_audio = c['_meta']['duration']
        print(f"\n=== {sub} | {rid} | dur={dur_audio:.1f}s ===")
        case_out = {'subtask': sub, 'recipe_id': rid, 'duration': dur_audio,
                    'audio_path': c['_meta']['path'], 'raw_answer': c.get('raw_answer'),
                    'queries': []}
        if sub == 'position':
            print(f"  Q: SECOND event? Raw answered: {c['raw_answer']!r}")
            ranges = []
            for q in qs:
                print(f"    When does {q['opt'][:70]!r}? → {q['response'][:80]!r} → {q.get('range')}")
                ranges.append((q['opt'], q.get('range')))
                case_out['queries'].append({'opt': q['opt'], 'response': q['response'][:200],
                                           'range': list(q['range']) if q.get('range') else None})
            # Sort by start time and check if raw's answer is at position 2
            valid = [(o, r) for o, r in ranges if r]
            valid.sort(key=lambda x: x[1][0])
            print(f"  Sorted by start time:")
            for i, (o, r) in enumerate(valid, 1):
                marker = ' ← raw\'s answer' if o == c['raw_answer'] else ''
                print(f"    {i}. {r}: {o[:60]}{marker}")
            actual_position = next((i for i,(o,r) in enumerate(valid,1) if o==c['raw_answer']), None)
            case_out['actual_position'] = actual_position
            case_out['expected_position'] = c['expected_position']
            case_out['verdict'] = 'inconsistent' if actual_position != c['expected_position'] else 'consistent'
            print(f"  >>> Expected 2nd, raw's answer at position {actual_position} in own timeline: {case_out['verdict']}")
        elif sub == 'duration':
            print(f"  Q: LONGEST event? Raw answered: {c['raw_answer']!r}")
            durs = []
            for q in qs:
                r = q.get('range')
                d = r[1]-r[0] if r else None
                marker = ' ← raw' if q['opt']==c['raw_answer'] else ''
                print(f"    {q['opt'][:60]}{marker}: response={q['response'][:60]!r} → range={r}, dur={d}")
                durs.append((q['opt'], d))
                case_out['queries'].append({'opt': q['opt'], 'response': q['response'][:200],
                                            'range': list(r) if r else None, 'computed_dur': d})
            valid = [(o, d) for o, d in durs if d is not None]
            valid.sort(key=lambda x: -x[1])
            print(f"  Sorted by duration (desc):")
            for i, (o, d) in enumerate(valid, 1):
                marker = ' ← raw\'s answer' if o == c['raw_answer'] else ''
                print(f"    {i}. dur={d:.2f}s: {o[:60]}{marker}")
            actual_rank = next((i for i,(o,d) in enumerate(valid,1) if o==c['raw_answer']), None)
            case_out['actual_rank'] = actual_rank
            case_out['verdict'] = 'consistent' if actual_rank == 1 else 'inconsistent'
            print(f"  >>> Raw's answer ranked {actual_rank} for longest: {case_out['verdict']}")
        elif sub == 'counting_distinct':
            q = qs[0]
            print(f"  Q: count distinct events? Raw answered: {c['raw_answer']}")
            print(f"  Followup response: {q['response'][:300]!r}")
            print(f"  Parsed ranges: {q.get('ranges')}")
            count = len(q.get('ranges', []))
            case_out['queries'].append({'opt': '__list__', 'response': q['response'],
                                        'parsed_ranges': q.get('ranges', [])})
            case_out['raw_listed_count'] = count
            case_out['verdict'] = 'consistent' if count == c['raw_answer'] else 'inconsistent'
            print(f"  >>> Raw said {c['raw_answer']} distinct events; listed {count}: {case_out['verdict']}")
        elif sub == 'counting_instance':
            q = qs[0]
            print(f"  Q: count occurrences of target? Raw answered: {c['raw_answer']}")
            print(f"  Followup response: {q['response'][:300]!r}")
            print(f"  Parsed ranges: {q.get('ranges')}")
            count = len(q.get('ranges', []))
            case_out['queries'].append({'opt': '__list__', 'response': q['response'],
                                        'parsed_ranges': q.get('ranges', [])})
            case_out['raw_listed_count'] = count
            case_out['verdict'] = 'consistent' if count == c['raw_answer'] else 'inconsistent'
            print(f"  >>> Raw said {c['raw_answer']} occurrences; listed {count}: {case_out['verdict']}")
        output['cases'].append(case_out)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(output, open(args.output, 'w'), indent=2, ensure_ascii=False)
    print(f"\nSaved → {args.output}")


if __name__ == '__main__':
    main()
