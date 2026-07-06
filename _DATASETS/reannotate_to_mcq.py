"""Re-annotate Reasoning_v1 metadata to MCQ format (R1-AQA style).

Output:
- Q: question + options (Python list) + R1-AQA instruction
- think: timeline (same as before)
- answer: text of correct option
"""
import json, re, random, sys
from pathlib import Path


def short_cap(c, n=None):
    """Return full caption (just strip trailing punctuation). No truncation."""
    return c.strip().rstrip('.').rstrip(',')


def get_unique_events(event_layout):
    """Return list of unique events (dedupe by caption, keep first occurrence in time order)."""
    seen = set()
    unique = []
    for ev in sorted(event_layout, key=lambda x: x['start']):
        cap = ev['caption']
        if cap not in seen:
            seen.add(cap)
            unique.append(ev)
    return unique


def build_options(correct_cap, other_caps, n_options=4, rng=None):
    """Build 4 options list including correct + 3 distractors from other_caps."""
    rng = rng or random
    short_correct = short_cap(correct_cap)
    options = [short_correct]
    candidates = [short_cap(c) for c in other_caps if short_cap(c) != short_correct]
    # Dedup
    seen = {short_correct}
    uniq = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    if len(uniq) >= n_options - 1:
        chosen = rng.sample(uniq, n_options - 1)
    else:
        # Pad with external pool (full caption phrases to match style)
        external = ["A bell rings", "Applause from a crowd", "Footsteps walking",
                    "Thunder rumbles", "Wind blowing through trees",
                    "An engine is running", "A person is speaking",
                    "Laughter from a crowd", "A knock on a door",
                    "A splash of water", "A loud crash sound",
                    "Music is playing in the background", "An emergency siren",
                    "Rain falling steadily", "Children playing in a park"]
        chosen = list(uniq)
        ext_pool = [e for e in external if e not in seen]
        rng.shuffle(ext_pool)
        chosen.extend(ext_pool[:n_options - 1 - len(uniq)])
    options.extend(chosen)
    rng.shuffle(options)
    return options, short_correct


def build_timeline_think(event_layout):
    """Render event_layout as compact timeline."""
    events = sorted(event_layout, key=lambda x: x['start'])
    lines = [f'{ev["start"]:.2f}-{ev["end"]:.2f}s: {ev["caption"]}.'
             for ev in events]
    return '<think>\n' + ' '.join(lines) + '\n</think>'


def make_q(question_body, options):
    return (
        f"{question_body} "
        f"Please choose the answer from the following options: {options}. "
        f"Output the thinking process in <think> </think> "
        f"and final answer in <answer> </answer>."
    )


def reannotate_sample(s, rng):
    """Convert a single reasoning sample to MCQ format. Returns new dict or None."""
    subtask = s['subtask']
    event_layout = sorted(s['event_layout'], key=lambda x: x['start'])
    if not event_layout:
        return None

    think_str = build_timeline_think(event_layout)

    if subtask == 'ordering':
        # Find target event = immediately before/after a reference
        # Need to redetect because original spans-format answer doesn't have ref info
        # Use answer_spans (target span) to find target event in layout
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or not isinstance(ans_spans, list):
            return None
        # ans_spans for ordering = [start, end]
        if len(ans_spans) == 2 and not isinstance(ans_spans[0], list):
            tgt_start, tgt_end = ans_spans
        else:
            return None
        # Find event matching target span
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev
                break
        if tgt_event is None:
            return None
        # Reference: parse from original Q
        # Original Q: "Locate the event that occurs IMMEDIATELY BEFORE/AFTER '{ref_short}'."
        m = re.search(r"IMMEDIATELY (BEFORE|AFTER) '(.*?)'", s['query'])
        if not m:
            return None
        direction = m.group(1).lower()
        ref_short = m.group(2)
        # Build options from other events (not target)
        other_caps = [ev['caption'] for ev in event_layout
                      if ev['caption'] != tgt_event['caption']]
        options, short_correct = build_options(tgt_event['caption'], other_caps, rng=rng)
        q_body = f"What sound event occurs IMMEDIATELY {direction.upper()} '{ref_short}'?"
        question = make_q(q_body, options)
        answer = f"<answer>{short_correct}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_ordering',
            'subtask': subtask,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question,
            'text': f"{think_str}\n{answer}",
            'options': options,
            'correct': short_correct,
        }

    elif subtask == 'nth':
        # N-th occurrence — repurpose to "Position": ask about distinct class position
        # Original ans = [start, end] for target instance
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or len(ans_spans) != 2 or isinstance(ans_spans[0], list):
            return None
        tgt_start, tgt_end = ans_spans
        # Find target event
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev
                break
        if tgt_event is None:
            return None
        # Get unique events in time order
        unique_events = get_unique_events(event_layout)
        # Find which distinct-position the target event corresponds to
        tgt_pos = None
        for idx, ev in enumerate(unique_events):
            if ev['caption'] == tgt_event['caption']:
                tgt_pos = idx
                break
        if tgt_pos is None or tgt_pos >= len(unique_events):
            return None
        # Map position number to ordinal text
        position_names = ['FIRST', 'SECOND', 'THIRD', 'FOURTH', 'FIFTH', 'SIXTH']
        if tgt_pos >= len(position_names):
            return None
        pos_name = position_names[tgt_pos]
        # Build options from other distinct events
        other_caps = [ev['caption'] for ev in unique_events
                      if ev['caption'] != tgt_event['caption']]
        options, short_correct = build_options(tgt_event['caption'], other_caps, rng=rng)
        q_body = f"What is the {pos_name} distinct sound event in the audio?"
        question = make_q(q_body, options)
        answer = f"<answer>{short_correct}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_position',
            'subtask': 'position',  # renamed
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question,
            'text': f"{think_str}\n{answer}",
            'options': options,
            'correct': short_correct,
        }

    elif subtask == 'counting':
        # Count target class instances → MCQ with numbers
        # Determine target class from query: "Locate ALL occurrences of '{target_short}'"
        m = re.search(r"Locate ALL occurrences of '(.*?)'", s['query'])
        if not m:
            return None
        target_short = m.group(1)
        # Count instances of target class
        count = sum(1 for ev in event_layout if ev.get('event_class') == 'target')
        if count == 0:
            return None
        # Build number options
        if count <= 4:
            correct_str = str(count)
        else:
            correct_str = '5 or more'
        # 4 number options: include correct + nearby
        base_options = ['1', '2', '3', '4', '5 or more']
        # Pick 4 including correct
        other_nums = [o for o in base_options if o != correct_str]
        rng.shuffle(other_nums)
        options = [correct_str] + other_nums[:3]
        rng.shuffle(options)
        q_body = f"How many times does '{target_short}' occur in the audio?"
        question = make_q(q_body, options)
        answer = f"<answer>{correct_str}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_counting',
            'subtask': subtask,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question,
            'text': f"{think_str}\n{answer}",
            'options': options,
            'correct': correct_str,
        }

    elif subtask == 'duration':
        # Longest/shortest event
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or len(ans_spans) != 2 or isinstance(ans_spans[0], list):
            return None
        tgt_start, tgt_end = ans_spans
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev
                break
        if tgt_event is None:
            return None
        # Direction from query
        m = re.search(r"LONGEST|SHORTEST", s['query'])
        if not m:
            return None
        direction = m.group(0)
        other_caps = [ev['caption'] for ev in event_layout
                      if ev['caption'] != tgt_event['caption']]
        options, short_correct = build_options(tgt_event['caption'], other_caps, rng=rng)
        q_body = f"Which sound event has the {direction} duration?"
        question = make_q(q_body, options)
        answer = f"<answer>{short_correct}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_duration',
            'subtask': subtask,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question,
            'text': f"{think_str}\n{answer}",
            'options': options,
            'correct': short_correct,
        }
    return None


def reannotate(in_path, out_path, seed=42):
    data = json.load(open(in_path))
    ann = data.get('annotation', data)
    rng = random.Random(seed)
    out = []
    fail = 0
    for s in ann:
        new = reannotate_sample(s, rng)
        if new is None:
            fail += 1
        else:
            out.append(new)
    json.dump({'annotation': out}, open(out_path, 'w'), indent=2, ensure_ascii=False)
    print(f'wrote {out_path}: {len(out)} succeed, {fail} failed')

    # Show samples
    from collections import Counter
    sc = Counter(s['subtask'] for s in out)
    print(f'subtasks: {dict(sc)}')
    print('\nSample outputs:')
    for st in ['ordering', 'position', 'counting', 'duration']:
        sub = [s for s in out if s['subtask'] == st]
        if not sub: continue
        s = sub[0]
        print(f'\n=== {st} ===')
        print(f'Q: {s["Q"][:300]}')
        print(f'text: {s["text"][:300]}')
        print(f'correct: {s["correct"]}')


if __name__ == "__main__":
    reannotate(
        "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/metadata/train_metadata.json",
        "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_reasoning_mcq_train.json",
    )
    print('\n' + '='*50)
    reannotate(
        "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/metadata/val_metadata.json",
        "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_reasoning_mcq_val.json",
    )
