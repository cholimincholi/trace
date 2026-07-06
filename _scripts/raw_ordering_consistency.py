"""For raw Qwen2-Audio samples that got ordering correct,
ask the model when each event (anchor X, predicted Y) happens, parse the time
ranges, and check whether the direction (before/after) is logically consistent.

If many "correct" answers come with self-inconsistent timings, then the raw
model is solving ordering by clip-level priors, not by grounded reasoning.
"""
import argparse, json, os, re, sys
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
import torch
import numpy as np
from tqdm import tqdm
from eval_trea import chunk_audio, prepare_batch_inputs, load_audio, MODEL_PATH
from models.model import load_model


VAL = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json'
RAW = '/home1/irteam/Qwen2Audio-GRPO/Eval/raw_qwen/reasoning_val_direct/all_results.json'


def get_direction(q_main):
    if re.search(r'\b(after|follow\w*|succeed\w*|next)\b', q_main, re.IGNORECASE): return 'after'
    if re.search(r'\b(before|preced\w*|prior)\b', q_main, re.IGNORECASE): return 'before'
    return None


def get_anchor(q):
    m = re.search(r"['\"]([^'\"]+)['\"]", q)
    return m.group(1) if m else None


def parse_time_range(text):
    """Parse 'start-end' seconds from response. Try patterns:
    '5.0-12.3', '5.0 to 12.3', '5s-12s', 'from 5 to 12 seconds', etc."""
    text = text.strip()
    # Pattern 1: NUM (s|sec|seconds)? (-|to|–|—) NUM (s|sec|seconds)?
    pats = [
        r'(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s*(?:-|to|–|—|until)\s*(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
        r'from\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s+to\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
        r'between\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s+and\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
        r'(\d+\.?\d*)\s+seconds?\s+(?:to|until)\s+(\d+\.?\d*)',
    ]
    for pat in pats:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                s, e = float(m.group(1)), float(m.group(2))
                if e > s and e < 200: return (s, e)
            except: pass
    # Pattern 2: starts at NUM (just start)
    m = re.search(r'starts?\s+at\s+(\d+\.?\d*)', text, re.IGNORECASE)
    if m:
        s = float(m.group(1)); return (s, s+1)  # rough singleton
    return None


def check_consistency(direction, range_X, range_Y):
    """direction: 'after' means Y is after X. 'before' means Y is before X.
    Use midpoints to compare."""
    if range_X is None or range_Y is None: return 'unparseable'
    mid_X = (range_X[0]+range_X[1])/2
    mid_Y = (range_Y[0]+range_Y[1])/2
    if direction == 'after':
        return 'consistent' if mid_Y > mid_X else 'inconsistent'
    if direction == 'before':
        return 'consistent' if mid_Y < mid_X else 'inconsistent'
    return 'unparseable'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    args = ap.parse_args()

    raw = json.load(open(RAW))
    rv = json.load(open(VAL)).get('annotation', None) or json.load(open(VAL))
    rv_map = {s['recipe_id']: s for s in rv if 'recipe_id' in s}

    # filter ordering correct, attach Q+direction+anchor+pred_Y
    items = []
    for r in raw:
        if r['subtask'] != 'ordering' or not r['answer_correct']: continue
        meta = rv_map.get(r['recipe_id'])
        if not meta: continue
        q = meta.get('Q','')
        q_main = re.split(r'Please choose', q, maxsplit=1, flags=re.IGNORECASE)[0]
        d = get_direction(q_main)
        anchor = get_anchor(q)
        Y = r['pred_answer']
        if not (d and anchor and Y and Y != anchor):
            continue
        items.append({
            'recipe_id': r['recipe_id'], 'path': meta['path'],
            'duration': meta.get('total_duration', meta.get('duration', 0)),
            'direction': d, 'anchor_X': anchor, 'pred_Y': Y,
        })
    print(f"Ordering correct items with direction parsed: {len(items)}")

    # Build (item × {X,Y}) queries → 2 per item
    queries = []
    for it in items:
        for event_key, event_text in [('X', it['anchor_X']), ('Y', it['pred_Y'])]:
            prompt = (f"When does \"{event_text}\" happen in the audio? "
                      f"Output the start and end times in seconds only "
                      f"(e.g., 5.0 to 12.0).")
            queries.append({'item': it, 'event': event_key, 'event_text': event_text,
                            'prompt': prompt})
    print(f"Total queries to run: {len(queries)}")

    # Load raw model
    device = torch.device("cuda")
    config = {"model_path": MODEL_PATH, "lora": False, "lora_rank": 32,
              "lora_alpha": 64, "lora_dropout": 0.1,
              "freeze_audio_tower": True, "freeze_projector": False, "ckpt": None}
    print("Loading raw Qwen2-Audio...")
    model, processor = load_model(config); model = model.to(device).eval()

    # Batch inference
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(queries) + args.batch_size - 1) // args.batch_size
    for bi in tqdm(range(n_batches), desc='queries'):
        batch = queries[bi*args.batch_size : (bi+1)*args.batch_size]
        bc, bp = [], []
        for q in batch:
            try:
                wav = load_audio(q['item']['path'])
            except Exception:
                q['response'] = ''; continue
            bc.append(chunk_audio(wav)); bp.append(q['prompt'])
        if not bc: continue
        inputs = prepare_batch_inputs(processor, bc, bp, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(input_ids=inputs["input_ids"],
                                 attention_mask=inputs["attention_mask"],
                                 input_features=inputs["input_features"],
                                 feature_attention_mask=inputs["feature_attention_mask"],
                                 n_chunks=inputs["n_chunks"], **gen_kwargs)
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resps = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        idx = 0
        for q in batch:
            if 'response' in q: continue
            q['response'] = resps[idx]; idx += 1

    # Aggregate per-item
    from collections import defaultdict
    by_item = defaultdict(dict)
    for q in queries:
        rid = q['item']['recipe_id']
        by_item[rid][q['event']] = {
            'event_text': q['event_text'],
            'response': q.get('response',''),
            'range': parse_time_range(q.get('response','')),
        }
        by_item[rid]['_item'] = q['item']

    from collections import Counter
    cnt = Counter()
    rows = []
    for rid, v in by_item.items():
        item = v['_item']
        rX = v.get('X', {}).get('range')
        rY = v.get('Y', {}).get('range')
        verdict = check_consistency(item['direction'], rX, rY)
        cnt[verdict] += 1
        rows.append({
            'recipe_id': rid, 'direction': item['direction'],
            'anchor_X': item['anchor_X'][:80], 'pred_Y': item['pred_Y'][:80],
            'X_response': v.get('X',{}).get('response','')[:100],
            'Y_response': v.get('Y',{}).get('response','')[:100],
            'range_X': rX, 'range_Y': rY, 'verdict': verdict,
        })

    print("\n=== Logical consistency on raw-correct ordering samples ===")
    n_tot = sum(cnt.values())
    for k in ['consistent', 'inconsistent', 'unparseable']:
        v = cnt[k]; print(f"  {k:<14} {v:>3}/{n_tot} ({100*v/n_tot:.1f}%)")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({'summary': dict(cnt), 'n': n_tot, 'rows': rows},
              open(args.output, 'w'), indent=2, ensure_ascii=False)
    print(f"Saved → {args.output}")


if __name__ == '__main__':
    main()
