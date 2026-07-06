"""Build paper-quality joint SFT data.

1. AMR think:  AudioCapsConcat_v6 metadata → filter 10 ≤ dur ≤ 70 → 28k+
2. Reasoning think:  sft_mcq_v2_train_think_15k.json → stratified subsample 10k
3. Joint: AMR + Reasoning combined for explicit-task SFT.
"""
import json, random, re
from pathlib import Path
from collections import Counter


# Strip format instructions that were baked into Reasoning Q (so explicit_task
# prefix + per-task instruction in dataset.py doesn't duplicate it).
STRIP_PATTERNS = [
    r"\s*Output the thinking process in <think>\s*</think>\s*and final answer in <answer>\s*</answer>\.\s*$",
]


def clean_q(q: str) -> str:
    out = q
    for pat in STRIP_PATTERNS:
        out = re.sub(pat, "", out).rstrip()
    return out


# -----------------------------------------------------------------------------
# AMR think builder (from existing build_amr_think_annotation.py logic)
# -----------------------------------------------------------------------------
def short_cap(c):
    return c.strip().rstrip('.').rstrip(',')


def build_timeline_think(meta):
    events = []
    target_caption = meta.get('target_info', {}).get('caption', meta.get('query', 'target'))
    for span in meta.get('target_spans', []):
        events.append((span[0], span[1], target_caption))
    distr_info = meta.get('distractor_info', [])
    distr_spans = meta.get('distractor_spans', [])
    for i, span in enumerate(distr_spans):
        cap = distr_info[i].get('caption', f'event {i}') if i < len(distr_info) else f'event {i}'
        events.append((span[0], span[1], cap))
    events.sort(key=lambda x: x[0])
    if not events:
        return None
    lines = [f'{s:.2f}-{e:.2f}s: {short_cap(c)}.' for s, e, c in events]
    return '<think>\n' + ' '.join(lines) + '\n</think>'


def build_answer(meta):
    spans = meta.get('target_spans', [])
    if not spans:
        return None
    if len(spans) == 1:
        s, e = spans[0]
        return f"<answer>{s:.3f} to {e:.3f}</answer>"
    parts = [f"{s:.3f} to {e:.3f}" for s, e in spans]
    return f"<answer>{', '.join(parts)}</answer>"


def build_amr_samples(metadata_path, dur_min=10.0, dur_max=70.0):
    data = json.load(open(metadata_path))
    ann = data.get('annotation', data) if isinstance(data, dict) else data
    print(f'[AMR] loaded {len(ann)} from metadata')
    before = len(ann)
    ann = [
        s for s in ann
        if s.get('success')
        and s.get('target_spans')
        and dur_min <= s.get('total_duration', 0) <= dur_max
    ]
    print(f'[AMR] after filter (success + target_spans + {dur_min}≤dur≤{dur_max}): {len(ann)} (-{before-len(ann)})')

    out = []
    fail = 0
    for s in ann:
        think = build_timeline_think(s)
        answer = build_answer(s)
        if think is None or answer is None:
            fail += 1
            continue
        target_caption = s.get('target_info', {}).get('caption', '')
        target_short = ' '.join(target_caption.strip().split()[:14])
        if len(s.get('target_spans', [])) > 1:
            Q = f"Find ALL moments when '{target_short}' occurs."
        else:
            Q = f"Find the moment when '{target_short}' occurs."
        out.append({
            'recipe_id': s['sample_id'],
            'task': 'grounding',
            'is_negative': False,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s.get('total_duration', 0),
            'Q': Q,
            'text': f"{think}\n{answer}",
            'mode': s.get('mode', 'single'),
            'subtask': 'amr',
        })
    print(f'[AMR] generated {len(out)} samples ({fail} failed)')
    return out


# -----------------------------------------------------------------------------
# Reasoning subsample
# -----------------------------------------------------------------------------
def subsample_reasoning(reasoning_path, target_n=10000, seed=42):
    """Stratified by subtask, target ratios: ordering 35%, nth 30%, counting 20%, duration 15%."""
    RATIOS = {'ordering': 0.35, 'position': 0.30, 'counting': 0.20, 'duration': 0.15}
    # The MCQ json uses 'task' = reasoning_<subtask>; the subtask key was renamed in v2
    # Let's normalize: use 'subtask' field or map task → subtask
    TASK_TO_KEY = {
        'reasoning_ordering': 'ordering',
        'reasoning_position': 'position',
        'reasoning_counting': 'counting',
        'reasoning_duration': 'duration',
    }

    data = json.load(open(reasoning_path))
    ann = data.get('annotation', data) if isinstance(data, dict) else data
    print(f'[Reasoning] loaded {len(ann)} samples')

    by_key = {k: [] for k in RATIOS}
    for s in ann:
        t = s.get('task', '')
        k = TASK_TO_KEY.get(t)
        if k is None:
            continue
        by_key[k].append(s)

    rng = random.Random(seed)
    out = []
    for k, ratio in RATIOS.items():
        n_want = int(round(target_n * ratio))
        avail = by_key[k]
        if len(avail) < n_want:
            print(f'[Reasoning] {k}: want {n_want}, have only {len(avail)}; taking all')
            chosen = avail
        else:
            chosen = rng.sample(avail, n_want)
        out.extend(chosen)
        print(f'[Reasoning] {k}: {len(chosen)} / {len(avail)} ({100*ratio:.0f}% target)')
    rng.shuffle(out)

    # Strip baked format instructions from Q (explicit_task dispatch will add per-task)
    stripped = 0
    for s in out:
        new_q = clean_q(s['Q'])
        if new_q != s['Q']:
            s['Q'] = new_q
            stripped += 1
    print(f'[Reasoning] stripped baked instruction from Q in {stripped} samples')
    print(f'[Reasoning] total subsampled: {len(out)}')
    return out


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    AMR_META = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v6/metadata/train_metadata.json'
    REASONING_SRC = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_train_think_15k.json'

    AMR_OUT = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v6/sft_amr_think_28k_paper.json'
    REASONING_OUT = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_think_10k_paper.json'
    JOINT_OUT = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_paper_sft.json'

    print('=== Stage 1: AMR think ===')
    amr = build_amr_samples(AMR_META, dur_min=10.0, dur_max=70.0)
    json.dump({'annotation': amr}, open(AMR_OUT, 'w'), indent=2, ensure_ascii=False)
    print(f'Wrote {AMR_OUT}: {len(amr)} samples')

    print()
    print('=== Stage 2: Reasoning subsample 10k ===')
    reason = subsample_reasoning(REASONING_SRC, target_n=10000, seed=42)
    json.dump({'annotation': reason}, open(REASONING_OUT, 'w'), indent=2, ensure_ascii=False)
    print(f'Wrote {REASONING_OUT}: {len(reason)} samples')

    print()
    print('=== Stage 3: Joint merge ===')
    joint = amr + reason
    random.Random(42).shuffle(joint)
    json.dump({'annotation': joint}, open(JOINT_OUT, 'w'), indent=2, ensure_ascii=False)
    print(f'Wrote {JOINT_OUT}: {len(joint)} samples (AMR {len(amr)} + Reasoning {len(reason)})')

    # Task counts
    cnt = Counter(s.get('task', '?') for s in joint)
    print(f'Task distribution: {dict(cnt)}')

    # Show 2 of each task
    print('\n=== Sample previews ===')
    seen = set()
    for s in joint:
        t = s.get('task', '?')
        if t in seen:
            continue
        seen.add(t)
        print(f'\n--- {t} (subtask={s.get("subtask","")}) ---')
        print(f'Q: {s["Q"][:200]}')
        print(f'text: {s["text"][:250]}')


if __name__ == '__main__':
    main()
