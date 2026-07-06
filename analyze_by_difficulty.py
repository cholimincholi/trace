"""Aggregate eval results by difficulty level (easy/medium/hard) for val_diff evals."""
import json, re, sys, glob, numpy as np
from collections import defaultdict

def parse_ans(t):
    m = re.search(r'<answer>\s*([\d.]+)\s*to\s*([\d.]+)\s*</answer>', t)
    if not m: m = re.search(r'([\d.]+)\s*to\s*([\d.]+)', t)
    if not m: return None
    try: return float(m.group(1).rstrip('.')), float(m.group(2).rstrip('.'))
    except: return None

def iou(p, g):
    if p is None: return 0.0
    ps,pe=p; gs,ge=g
    inter=max(0, min(pe,ge)-max(ps,gs)); union=max(pe,ge)-min(ps,gs)
    return inter/union if union>0 else 0.0

def score_dir(eval_dir, val_path):
    # Build path → difficulty mapping
    val_data = json.load(open(val_path))
    if isinstance(val_data, dict): val_data = val_data['annotation']
    path_to_diff = {s['path']: s['difficulty']['level'] for s in val_data}

    # Aggregate predictions
    files = sorted(glob.glob(f'{eval_dir}/eval_test_epoch_best_rank*.json'))
    seen = {}
    for f in files:
        d = json.load(open(f))
        for b in d:
            for i, pid in enumerate(b['id']):
                seen[pid] = (b['text'][i], b['ground_truth'][i])

    by_diff = defaultdict(list)
    for pid, (pred, gt) in seen.items():
        pp = parse_ans(pred); gg = parse_ans(gt)
        if gg is None: continue
        diff = path_to_diff.get(pid, '?')
        by_diff[diff].append(iou(pp, gg))

    return by_diff

if __name__ == '__main__':
    val_path = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_Val/sft_val_amr_1500.json'
    for d in sys.argv[1:]:
        print(f'\n=== {d} ===')
        by_diff = score_dir(d, val_path)
        for level in ['easy', 'medium', 'hard']:
            arr = np.array(by_diff.get(level, []))
            if len(arr) == 0:
                print(f'  {level}: no samples'); continue
            print(f'  {level:6s} (n={len(arr)}): mIoU={arr.mean()*100:.2f}  R@.3={(arr>=0.3).mean()*100:.2f}  R@.5={(arr>=0.5).mean()*100:.2f}  R@.7={(arr>=0.7).mean()*100:.2f}')
        # overall
        all_iou = sum(by_diff.values(), [])
        if all_iou:
            arr = np.array(all_iou)
            print(f'  ALL    (n={len(arr)}): mIoU={arr.mean()*100:.2f}')
        # gap
        e = np.array(by_diff.get('easy', [])).mean()*100 if by_diff.get('easy') else 0
        h = np.array(by_diff.get('hard', [])).mean()*100 if by_diff.get('hard') else 0
        if e and h:
            print(f'  GAP (Easy-Hard): {e-h:+.2f}')
