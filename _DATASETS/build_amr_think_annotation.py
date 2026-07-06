"""Generate AMR think annotation from AudioCapsConcat_v6 metadata.

Adds think = timeline of all events (target + distractors), answer = target span.
Subsample to N target samples.
"""
import json, random, sys
from pathlib import Path


def short_cap(c):
    return c.strip().rstrip('.').rstrip(',')


def build_timeline_think(meta):
    """Build think timeline from sample metadata.
    Combines target_spans + distractor_spans + their captions, time-sorted.
    """
    events = []
    # Target spans
    target_caption = meta.get('target_info', {}).get('caption', meta.get('query', 'target'))
    for span in meta.get('target_spans', []):
        events.append((span[0], span[1], target_caption))
    # Distractor spans
    distr_info = meta.get('distractor_info', [])
    distr_spans = meta.get('distractor_spans', [])
    for i, span in enumerate(distr_spans):
        if i < len(distr_info):
            cap = distr_info[i].get('caption', f'event {i}')
        else:
            cap = f'event {i}'
        events.append((span[0], span[1], cap))
    # Sort by start
    events.sort(key=lambda x: x[0])
    if not events:
        return None
    lines = [f'{s:.2f}-{e:.2f}s: {short_cap(c)}.' for s, e, c in events]
    return '<think>\n' + ' '.join(lines) + '\n</think>'


def build_answer(meta):
    """Build answer span string from target_spans."""
    target_spans = meta.get('target_spans', [])
    if not target_spans:
        return None
    if len(target_spans) == 1:
        s, e = target_spans[0]
        return f"<answer>{s:.3f} to {e:.3f}</answer>"
    else:
        parts = [f"{s:.3f} to {e:.3f}" for s, e in target_spans]
        return f"<answer>{', '.join(parts)}</answer>"


def main(in_path, out_path, n_target, seed=42):
    data = json.load(open(in_path))
    if isinstance(data, dict):
        ann = data.get('annotation', data)
    else:
        ann = data
    rng = random.Random(seed)
    print(f'Loaded {len(ann)} AMR samples')

    # Filter success + has target spans
    ann = [s for s in ann if s.get('success') and s.get('target_spans')]
    print(f'Valid: {len(ann)}')

    if len(ann) > n_target:
        ann = rng.sample(ann, n_target)
    print(f'Sampled: {len(ann)}')

    out = []; fail = 0
    for s in ann:
        think = build_timeline_think(s)
        answer = build_answer(s)
        if think is None or answer is None:
            fail += 1; continue
        # Determine query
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

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump({'annotation': out}, open(out_path, 'w'), indent=2, ensure_ascii=False)
    print(f'\nWrote {out_path}: {len(out)} succeed, {fail} failed')

    # Show 2 samples
    print('\n=== samples ===')
    for s in out[:2]:
        print(f'\nQ: {s["Q"]}')
        print(f'text:\n{s["text"]}')


if __name__ == '__main__':
    main(
        '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v6/metadata/train_metadata.json',
        '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v6/sft_amr_think_15k.json',
        n_target=15000,
    )
