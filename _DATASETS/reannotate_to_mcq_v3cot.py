"""Re-annotate Reasoning_v1 metadata to MCQ format v2 (R1-AQA style).

Improvements over v1:
1. OOA distractors (out-of-audio) — sampled from external AudioCaps pool
2. Multiple phrasing variants per sub-task (3-5 each)
3. Added "counting_distinct" sub-task (distinct sound types)

Output format:
- Q: question (1 of N phrasing variants) + options list + R1-AQA instruction
- think: timeline (timestamps + captions, same as v1)
- answer: correct option text
"""
import json, re, random, sys, os
from pathlib import Path
from collections import Counter

# ── v3cot: calc-CoT rationale injection + distinct-source labels ──────────────
SRC_COUNT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/source_count_crop_safe.json"
_CAP2SRC = None
def _cap2src():
    global _CAP2SRC
    if _CAP2SRC is None:
        _CAP2SRC = {}
        try:
            for r in json.load(open(SRC_COUNT_PATH)):
                if r.get("n_sources", -1) > 0:
                    _CAP2SRC[str(r["audiocap_id"])] = {"n": r["n_sources"], "sources": r.get("sources", [])}
        except Exception as e:
            print(f"[v3cot] WARN source_count load: {e}")
    return _CAP2SRC

def _inject(think_str, line):
    """Insert a calc-CoT reasoning line right before </think> (timeline stays canonical).
    NOCOT=1 -> skip injection (timeline-only think; ablation to isolate rationale effect)."""
    if os.environ.get("NOCOT") == "1" or not line:
        return think_str
    return think_str.replace("\n</think>", "\n" + line + "\n</think>")

def _norm_src(s):
    return re.sub(r'[^a-z0-9 ]+', '', str(s).lower()).strip()

def _distinct_sources(event_layout):
    """Fine-grained distinct sources across foreground clips via LLM source labels;
    fall back to clip caption when unlabeled. Returns ordered unique list."""
    c2s = _cap2src(); seen = set(); out = []
    for ev in sorted(event_layout, key=lambda x: x['start']):
        if ev.get('event_class') == 'background':
            continue
        rec = c2s.get(str(ev.get('audiocap_id')))
        srcs = rec["sources"] if rec and rec.get("sources") else [ev.get('caption', '')]
        for sname in srcs:
            k = _norm_src(sname)
            if k and k not in seen:
                seen.add(k); out.append(str(sname).strip())
    return out


# ── Load external caption pool for OOA distractors ────────────────────────────
TRAIN_JSON = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/train.json"


def load_external_pool():
    """Load all AudioCaps captions as external pool for OOA distractors."""
    data = json.load(open(TRAIN_JSON))
    if isinstance(data, dict) and "annotation" in data:
        data = data["annotation"]
    if isinstance(data, list):
        caps = []
        for item in data:
            if isinstance(item, dict):
                c = item.get("caption") or item.get("text")
                if c: caps.append(c)
            elif isinstance(item, str):
                caps.append(item)
        return list(set(caps))
    return []


# ── Phrasing variants ─────────────────────────────────────────────────────────
ORDERING_TEMPLATES = [
    "What sound event occurs immediately AFTER '{ref}'?",
    "Which sound is heard right after '{ref}'?",
    "Identify the sound event that follows '{ref}'.",
    "What audio event comes immediately after '{ref}'?",
    "Right after '{ref}' is heard, what occurs?",
]

ORDERING_BEFORE_TEMPLATES = [
    "What sound event occurs immediately BEFORE '{ref}'?",
    "Which sound is heard right before '{ref}'?",
    "Identify the sound event that precedes '{ref}'.",
    "What audio event comes immediately before '{ref}'?",
    "Just before '{ref}' is heard, what occurs?",
]

POSITION_TEMPLATES = [
    "What is the {POS} distinct sound event in the audio?",
    "Which sound is the {POS} one heard?",
    "Identify the {POS} sound event in the recording.",
    "What sound class is at position {POS} in the audio?",
    "Among the events, which is the {POS} one?",
]

COUNTING_INSTANCE_TEMPLATES = [
    "How many times does '{X}' occur in the audio?",
    "Count the number of '{X}' instances.",
    "How many '{X}' sounds are present?",
    "What is the count of '{X}' occurrences?",
    "How many times can '{X}' be heard?",
]

# B: DISTINCT TYPES (unique classes, repeats collapsed to one). Wording made
# EXPLICIT ("types/kinds/categories") so it is NOT confused with C (total events).
COUNTING_DISTINCT_TEMPLATES = [
    "How many different TYPES of sounds are present in the audio?",
    "How many distinct KINDS of sound can be heard (count each kind once)?",
    "What is the number of unique sound CATEGORIES?",
    "How many distinct sound CLASSES are in the recording?",
    "Counting each kind only once, how many different types of sound are there?",
]

# C: TOTAL EVENTS (every occurrence, repeats counted separately). Wording made
# EXPLICIT ("total/every occurrence/repeats included") to distinguish from B.
COUNTING_TOTAL_TEMPLATES = [
    "How many sound events occur in TOTAL (count every occurrence)?",
    "What is the total number of sound events in the audio?",
    "Counting every occurrence (repeats included), how many sound events are there?",
    "How many individual sound events happen in total?",
    "In total, how many sound events can be heard (count repeats separately)?",
]

PRESENCE_TEMPLATES = [
    "Can you identify the sound of '{X}' in the audio?",
    "Is the sound of '{X}' present in the sequence?",
    "Does '{X}' occur in the audio?",
    "Can the sound '{X}' be identified in the recording?",
    "Is '{X}' present among the sounds in the audio?",
]

_PRESENCE_ORDINALS = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']


def build_presence_options(is_present, position, n_unique, rng):
    """4-choice presence options (MMAU-aligned): a 'No, not present' + 'Yes, it is
    the N-th sound' variants. Returns (options, correct_text)."""
    no_opt = "No, it is not present."
    if is_present:
        pos = 0 if position is None else min(int(position), len(_PRESENCE_ORDINALS) - 1)
        correct = f"Yes, it is the {_PRESENCE_ORDINALS[pos]} sound."
        # distractor ordinals: other valid positions
        valid = max(2, min(n_unique, len(_PRESENCE_ORDINALS)))
        others = [i for i in range(valid) if i != pos]
        rng.shuffle(others)
        opts = [correct, no_opt]
        for i in others:
            cand = f"Yes, it is the {_PRESENCE_ORDINALS[i]} sound."
            if cand not in opts:
                opts.append(cand)
            if len(opts) >= 4:
                break
        # pad to 4 if still short
        i = 0
        while len(opts) < 4 and i < len(_PRESENCE_ORDINALS):
            cand = f"Yes, it is the {_PRESENCE_ORDINALS[i]} sound."
            if cand not in opts:
                opts.append(cand)
            i += 1
        opts = opts[:4]
    else:
        correct = no_opt
        idxs = list(range(len(_PRESENCE_ORDINALS)))
        rng.shuffle(idxs)
        opts = [correct] + [f"Yes, it is the {_PRESENCE_ORDINALS[i]} sound." for i in idxs[:3]]
    rng.shuffle(opts)
    return opts, correct


DURATION_TEMPLATES = {
    "LONGEST": [
        "Which sound event has the LONGEST duration?",
        "Identify the sound that lasts the longest time.",
        "Which audio event is heard for the longest time?",
        "What is the longest sound in the audio?",
        "Among the events, which has the greatest duration?",
    ],
    "SHORTEST": [
        "Which sound event has the SHORTEST duration?",
        "Identify the sound that lasts the shortest time.",
        "Which audio event is heard for the least amount of time?",
        "What is the shortest sound in the audio?",
        "Among the events, which has the smallest duration?",
    ],
}


# Scalar-duration: ask the LENGTH (in seconds) of a ranked event, not "which sound".
# Fills the answer-type gap (TSQA "what is the duration of X" -> "2.7 seconds")
# that the locate-event (span) training never covers.
DURATION_VALUE_TEMPLATES = {
    "longest":        ["How many seconds does the LONGEST sound last?",
                       "What is the duration, in seconds, of the longest event?",
                       "How long (in seconds) is the longest sound in the audio?"],
    "shortest":       ["How many seconds does the SHORTEST sound last?",
                       "What is the duration, in seconds, of the shortest event?",
                       "How long (in seconds) is the shortest sound in the audio?"],
    "second longest": ["How many seconds does the SECOND LONGEST sound last?",
                       "What is the duration, in seconds, of the second longest event?"],
    "second shortest":["How many seconds does the SECOND SHORTEST sound last?",
                       "What is the duration, in seconds, of the second shortest event?"],
}


DURATION_NAMED_TEMPLATES = [
    "What is the duration, in seconds, of '{X}'?",
    "How many seconds does '{X}' last?",
    "How long (in seconds) is '{X}' in the audio?",
]
_ORDINALS = ["first", "second", "third", "fourth", "fifth"]
DURATION_OCC_TEMPLATES = [
    "How many seconds does the {ORD} occurrence of '{X}' last?",
    "What is the duration, in seconds, of the {ORD} '{X}' sound?",
    "How long (in seconds) is the {ORD} occurrence of '{X}'?",
]


def _fmt_secs(x):
    return f"{x:.1f} seconds"


def _fg_events(event_layout):
    return [ev for ev in event_layout if ev.get('event_class') != 'background'
            and ev['end'] > ev['start']]


def _duration_options(corr, other_vals, rng):
    """4 options: correct + 3 distractors from other events' durations,
    padded with near-values if too few. Returns options list or None."""
    corr = round(corr, 1)
    corr_str = _fmt_secs(corr)
    others = []
    for v in other_vals:
        v = round(v, 1)
        if abs(v - corr) >= 0.1 and _fmt_secs(v) not in others:
            others.append(_fmt_secs(v))
    rng.shuffle(others)
    distractors = others[:3]
    step = 1
    while len(distractors) < 3:
        for cand in (round(corr + 0.5 * step, 1), round(corr - 0.5 * step, 1)):
            s = _fmt_secs(cand)
            if cand > 0 and abs(cand - corr) >= 0.1 and s not in distractors:
                distractors.append(s)
            if len(distractors) >= 3:
                break
        step += 1
        if step > 20:
            return None
    options = [corr_str] + distractors[:3]
    rng.shuffle(options)
    return corr_str, options


def build_duration_value(event_layout, rng):
    """RANK form: ask the LENGTH (s) of the longest/shortest/Nth event."""
    evs = _fg_events(event_layout)
    if len(evs) < 2:
        return None
    by_dur = sorted(evs, key=lambda e: e['end'] - e['start'])
    n = len(by_dur)
    ranks = {"longest": by_dur[-1], "shortest": by_dur[0]}
    if n >= 3:
        ranks["second longest"] = by_dur[-2]
        ranks["second shortest"] = by_dur[1]
    direction = rng.choice(list(ranks.keys()))
    tgt = ranks[direction]
    corr = tgt['end'] - tgt['start']
    others = [ev['end'] - ev['start'] for ev in by_dur if ev is not tgt]
    res = _duration_options(corr, others, rng)
    if res is None:
        return None
    corr_str, options = res
    return rng.choice(DURATION_VALUE_TEMPLATES[direction]), corr_str, options


def build_duration_named(event_layout, rng):
    """NAMED form: ask the LENGTH (s) of a specifically-named (unique) event."""
    evs = _fg_events(event_layout)
    if len(evs) < 2:
        return None
    shorts = [' '.join(ev['caption'].strip().rstrip('.').split()[:6]) for ev in evs]
    from collections import Counter
    cnt = Counter(shorts)
    uniq = [ev for ev, sh in zip(evs, shorts) if cnt[sh] == 1]
    if not uniq:
        return None
    tgt = rng.choice(uniq)
    corr = tgt['end'] - tgt['start']
    others = [ev['end'] - ev['start'] for ev in evs if ev is not tgt]
    res = _duration_options(corr, others, rng)
    if res is None:
        return None
    corr_str, options = res
    q = rng.choice(DURATION_NAMED_TEMPLATES).format(X=full_cap(tgt['caption']))
    return q, corr_str, options


def build_occurrence_duration(event_layout, query, rng):
    """OCCURRENCE form: ask the LENGTH (s) of the first/Nth occurrence of the
    repeated target source. Needs >=2 target events (counting metadata)."""
    m = re.search(r"Locate ALL occurrences of '(.*?)'", query or "")
    if not m:
        return None
    target_short = m.group(1)
    tgts = sorted([ev for ev in event_layout if ev.get('event_class') == 'target'
                   and ev['end'] > ev['start']], key=lambda e: e['start'])
    if len(tgts) < 2:
        return None
    k = int(rng.randint(0, min(len(tgts), len(_ORDINALS)) - 1))
    ordinal = "last" if (k == len(tgts) - 1 and rng.random() < 0.5) else _ORDINALS[k]
    tgt = tgts[-1] if ordinal == "last" else tgts[k]
    corr = tgt['end'] - tgt['start']
    others = [ev['end'] - ev['start'] for ev in _fg_events(event_layout) if ev is not tgt]
    res = _duration_options(corr, others, rng)
    if res is None:
        return None
    corr_str, options = res
    q = rng.choice(DURATION_OCC_TEMPLATES).format(ORD=ordinal, X=target_short)
    return q, corr_str, options


def full_cap(c):
    """Return full caption (just strip trailing punctuation)."""
    return c.strip().rstrip('.').rstrip(',')


def get_unique_events(event_layout):
    """Distinct = sound TYPE (class), by GROUP not audiocap_id. v3 represents the target
    class with DIFFERENT recordings (different audiocap_ids), so we count the whole target
    group as 1 type, and each distractor (a different class) as 1. → distinct = 1 + #distractors."""
    seen_target = False
    unique = []
    for ev in sorted(event_layout, key=lambda x: x['start']):
        if ev.get('event_class') == 'background':
            continue   # sustained nested layer: not a countable/positional discrete event
        if ev.get('event_class') == 'target':
            if not seen_target:
                seen_target = True
                unique.append(ev)
        else:
            unique.append(ev)   # each distractor = its own distinct class
    return unique


def build_options(correct_text, in_audio_caps, external_pool, n_options=4, rng=None):
    """Build 4 options: correct + 3 OOA distractors.

    in_audio_caps: list of captions in current audio (to EXCLUDE from external)
    external_pool: list of all AudioCaps captions
    """
    rng = rng or random
    options = [correct_text]
    # Build exclusion set
    in_audio_set = {full_cap(c) for c in in_audio_caps}
    in_audio_set.add(full_cap(correct_text))

    # Available external = pool minus in-audio
    available = [full_cap(c) for c in external_pool if full_cap(c) not in in_audio_set]
    if len(available) < n_options - 1:
        return None
    distractors = rng.sample(available, n_options - 1)
    options.extend(distractors)
    rng.shuffle(options)
    return options


def build_options_numeric(correct_num_str, rng):
    """For counting: 4 number options with NEAR-answer distractors (supports any
    count up to the cap, not just 0-6). Distractors picked by closeness so high
    counts get plausible neighbours instead of always 0-6."""
    try:
        correct = int(correct_num_str)
    except ValueError:
        correct = 1
    cands = []
    for d in range(1, 30):
        for c in (correct - d, correct + d):
            if c >= 0 and c != correct and str(c) not in cands:
                cands.append(str(c))
        if len(cands) >= 6:
            break
    rng.shuffle(cands)
    options = [correct_num_str] + cands[:3]
    rng.shuffle(options)
    return options


def build_timeline_think(event_layout):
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


def reannotate_sample(s, external_pool, rng):
    """Convert a single reasoning sample to MCQ v2 format."""
    subtask = s['subtask']
    # copy so canonicalization doesn't mutate the source metadata
    event_layout = [dict(ev) for ev in sorted(s['event_layout'], key=lambda x: x['start'])]
    if not event_layout:
        return None
    # The target class is built from MULTIPLE recordings (same class, DIFFERENT
    # captions per occurrence). Unify them to ONE canonical caption so the repeated
    # target reads as the SAME sound in the timeline → countable/positionable, and
    # consistent through rephrase. Keep ALL original captions for distractor exclusion.
    orig_caps = [ev['caption'] for ev in event_layout]
    tcaps = [ev['caption'] for ev in event_layout if ev.get('event_class') == 'target']
    if tcaps:
        canon = tcaps[0]
        for ev in event_layout:
            if ev.get('event_class') == 'target':
                ev['caption'] = canon
    in_audio_caps = orig_caps + [ev['caption'] for ev in event_layout]
    think_str = build_timeline_think(event_layout)

    if subtask == 'ordering':
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or len(ans_spans) != 2 or isinstance(ans_spans[0], list):
            return None
        tgt_start, tgt_end = ans_spans
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev; break
        if tgt_event is None:
            return None
        # Parse direction + reference from original query
        m = re.search(r"IMMEDIATELY (BEFORE|AFTER) '(.*?)'", s['query'])
        if not m:
            return None
        direction = m.group(1)
        ref_short = m.group(2)
        # Template
        if direction == "AFTER":
            template = rng.choice(ORDERING_TEMPLATES)
        else:
            template = rng.choice(ORDERING_BEFORE_TEMPLATES)
        q_body = template.format(ref=ref_short)
        correct_text = full_cap(tgt_event['caption'])
        options = build_options(correct_text, in_audio_caps, external_pool, rng=rng)
        if options is None: return None
        question = make_q(q_body, options)
        answer = f"<answer>{correct_text}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_ordering', 'subtask': subtask,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question, 'text': f"{_inject(think_str, 'On the timeline, the event ' + ('after' if direction=='AFTER' else 'before') + ' the referenced sound is ' + correct_text + ', so that is the answer.')}\n{answer}",
            'options': options, 'correct': correct_text,
        }

    elif subtask == 'nth':  # → Position
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or len(ans_spans) != 2 or isinstance(ans_spans[0], list):
            return None
        tgt_start, tgt_end = ans_spans
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev; break
        if tgt_event is None: return None
        unique_events = get_unique_events(event_layout)
        tgt_pos = None
        # The target class appears as MULTIPLE recordings (different captions); the
        # answer span may be a later occurrence whose caption ≠ the first target's.
        # unique_events dedups the target group to its FIRST instance, so match the
        # target occurrence by event_class (→ the target group's position), not by
        # caption. Distractors are unique → match by caption.
        if tgt_event.get('event_class') == 'target':
            for idx, ev in enumerate(unique_events):
                if ev.get('event_class') == 'target':
                    tgt_pos = idx; break
        else:
            for idx, ev in enumerate(unique_events):
                if ev['caption'] == tgt_event['caption']:
                    tgt_pos = idx; break
        if tgt_pos is None or tgt_pos >= len(unique_events):
            return None
        position_names = ['FIRST', 'SECOND', 'THIRD', 'FOURTH', 'FIFTH', 'SIXTH']
        if tgt_pos >= len(position_names): return None
        pos_name = position_names[tgt_pos]
        template = rng.choice(POSITION_TEMPLATES)
        q_body = template.format(POS=pos_name)
        # correct answer = the caption shown in the timeline at that position
        correct_text = full_cap(unique_events[tgt_pos]['caption'])
        options = build_options(correct_text, in_audio_caps, external_pool, rng=rng)
        if options is None: return None
        question = make_q(q_body, options)
        answer = f"<answer>{correct_text}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_position', 'subtask': 'position',
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question, 'text': f"{_inject(think_str, 'Ordering the events by onset, the ' + pos_name.lower() + ' sound is ' + correct_text + '.')}\n{answer}",
            'options': options, 'correct': correct_text,
        }

    elif subtask == 'counting':
        # OCCURRENCE-DURATION (scalar): carve ~20% of counting samples that have a
        # repeated target -> "how long is the Nth occurrence of X?" -> "X.X seconds".
        # (counting metadata is the only source with repeated same-source events.)
        if rng.random() < 0.20:
            od = build_occurrence_duration(event_layout, s.get('query', ''), rng)
            if od is not None:
                q_body, correct_text, options = od
                question = make_q(q_body, options)
                answer = f"<answer>{correct_text}</answer>"
                return {
                    'recipe_id': s['sample_id'],
                    'task': 'reasoning_duration', 'subtask': 'duration_value',
                    'path': s['audio_path'] if s['audio_path'].startswith('/')
                            else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
                    'total_duration': s['total_duration'],
                    'Q': question, 'text': f"{_inject(think_str, 'Reading the relevant span length from the timeline, the answer is ' + str(correct_text) + '.')}\n{answer}",
                    'options': options, 'correct': correct_text,
                }
            # else fall through to normal counting
        # 2-way split (50/50): instance (occurrences of target X) / distinct (unique classes).
        # count3 reverted: NO counting_total, cap back to 6 (canonical Fair lineage).
        CAP = 6
        # DISTINCT_ONLY=1 -> force distinct-type counting (for single-source rebuild)
        r = 1.0 if os.environ.get("DISTINCT_ONLY") == "1" else rng.random()
        if r < 0.5:
            # INSTANCE (how many times does target X occur)
            m = re.search(r"Locate ALL occurrences of '(.*?)'", s['query'])
            if not m: return None
            target_short = m.group(1)
            count = sum(1 for ev in event_layout if ev.get('event_class') == 'target')
            if count == 0: return None
            correct_str = str(min(count, CAP))
            q_body = rng.choice(COUNTING_INSTANCE_TEMPLATES).format(X=target_short)
            sub_label = 'counting_instance'
            reasoning = f"The queried sound occurs {min(count, CAP)} time(s) on the timeline, so the answer is {correct_str}."
        else:
            # DISTINCT SOURCES (fine-grained via LLM source labels, repeats collapsed)
            dsl = _distinct_sources(event_layout)
            n_distinct = len(dsl)
            if n_distinct == 0: return None
            correct_str = str(min(n_distinct, CAP))
            q_body = rng.choice(COUNTING_DISTINCT_TEMPLATES)
            sub_label = 'counting_distinct'
            shown = ", ".join(dsl[:CAP])
            reasoning = f"The distinct sound sources are: {shown}; counting them gives {correct_str}."
        options = build_options_numeric(correct_str, rng)
        question = make_q(q_body, options)
        answer = f"<answer>{correct_str}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_counting', 'subtask': sub_label,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question, 'text': f"{_inject(think_str, reasoning)}\n{answer}",
            'options': options, 'correct': correct_str,
        }

    elif subtask == 'duration':
        # duration budget split: 50% label / 25% rank-value / 25% named-value
        #   label  ("which sound is longest?" -> caption)              [existing]
        #   value  ("how many seconds is the longest / is 'X'?" -> "X.X seconds")  [new]
        if rng.random() < 0.5:
            builder = build_duration_value if rng.random() < 0.5 else build_duration_named
            dv = builder(event_layout, rng)
            if dv is not None:
                q_body, correct_text, options = dv
                question = make_q(q_body, options)
                answer = f"<answer>{correct_text}</answer>"
                return {
                    'recipe_id': s['sample_id'],
                    'task': 'reasoning_duration', 'subtask': 'duration_value',
                    'path': s['audio_path'] if s['audio_path'].startswith('/')
                            else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
                    'total_duration': s['total_duration'],
                    'Q': question, 'text': f"{_inject(think_str, 'Reading the relevant span length from the timeline, the answer is ' + str(correct_text) + '.')}\n{answer}",
                    'options': options, 'correct': correct_text,
                }
            # fall through to label form if value form not buildable
        ans_spans = s.get('answer_spans', [])
        if not ans_spans or len(ans_spans) != 2 or isinstance(ans_spans[0], list):
            return None
        tgt_start, tgt_end = ans_spans
        tgt_event = None
        for ev in event_layout:
            if abs(ev['start'] - tgt_start) < 0.5 and abs(ev['end'] - tgt_end) < 0.5:
                tgt_event = ev; break
        if tgt_event is None: return None
        m = re.search(r"LONGEST|SHORTEST", s['query'])
        if not m: return None
        direction = m.group(0)
        template = rng.choice(DURATION_TEMPLATES[direction])
        q_body = template
        correct_text = full_cap(tgt_event['caption'])
        options = build_options(correct_text, in_audio_caps, external_pool, rng=rng)
        if options is None: return None
        question = make_q(q_body, options)
        answer = f"<answer>{correct_text}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_duration', 'subtask': subtask,
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question, 'text': f"{_inject(think_str, 'Comparing the event lengths, the ' + direction.lower() + ' sound lasts about ' + format(tgt_event['end']-tgt_event['start'], '.1f') + ' seconds, which is ' + correct_text + '.')}\n{answer}",
            'options': options, 'correct': correct_text,
        }

    elif subtask == 'presence':
        is_present = bool(s.get('is_present', False))
        qcap = s.get('query_caption') or ''
        if not qcap:
            return None
        position = s.get('presence_position')
        n_unique = len(get_unique_events(event_layout))
        template = rng.choice(PRESENCE_TEMPLATES)
        q_body = template.format(X=full_cap(qcap))
        options, correct_text = build_presence_options(is_present, position, n_unique, rng)
        question = make_q(q_body, options)
        answer = f"<answer>{correct_text}</answer>"
        return {
            'recipe_id': s['sample_id'],
            'task': 'reasoning_presence', 'subtask': 'presence',
            'path': s['audio_path'] if s['audio_path'].startswith('/')
                    else f"/home1/irteam/Qwen2Audio-GRPO/{s['audio_path']}",
            'total_duration': s['total_duration'],
            'Q': question, 'text': f"{_inject(think_str, ('Scanning the timeline, the queried sound is ' + ('present' if is_present else 'not present') + ', so the answer is ' + correct_text.rstrip('.') + '.'))}\n{answer}",
            'options': options, 'correct': correct_text,
        }

    return None


def reannotate(in_path, out_path_think, out_path_nothink, external_pool, seed=42):
    data = json.load(open(in_path))
    ann = data.get('annotation', data)
    rng = random.Random(seed)
    out_think = []; out_nothink = []; fail = 0
    for s in ann:
        new = reannotate_sample(s, external_pool, rng)
        if new is None: fail += 1; continue
        new['is_poly'] = s.get('is_poly')   # carry orthogonal poly flag through
        # think version (text = think + answer) - already in new['text']
        out_think.append(new)
        # nothink version: text = answer only
        nothink = dict(new)
        # Extract answer from new['text']
        import re
        m = re.search(r'<answer>(.*?)</answer>', new['text'], re.DOTALL)
        if m:
            nothink['text'] = f"<answer>{m.group(1).strip()}</answer>"
        else:
            nothink['text'] = new['text']
        out_nothink.append(nothink)

    json.dump({'annotation': out_think}, open(out_path_think, 'w'), indent=2, ensure_ascii=False)
    json.dump({'annotation': out_nothink}, open(out_path_nothink, 'w'), indent=2, ensure_ascii=False)
    print(f'wrote think:   {out_path_think}: {len(out_think)} succeed')
    print(f'wrote nothink: {out_path_nothink}: {len(out_nothink)} succeed')
    print(f'failed: {fail}')

    sc = Counter(s['subtask'] for s in out_think)
    print(f'subtasks: {dict(sc)}')

    # Show 1 sample per subtask (think version)
    print('\n=== think samples per subtask ===')
    for st in ['ordering', 'position', 'counting_instance', 'counting_distinct', 'counting_total', 'duration', 'presence']:
        sub = [s for s in out_think if s['subtask'] == st]
        if not sub: continue
        s = sub[0]
        print(f'\n--- {st} ---')
        print(f'Q: {s["Q"][:200]}')
        print(f'think+answer: {s["text"][:200]}')

    print('\n=== nothink samples per subtask ===')
    for st in ['ordering', 'position', 'counting_instance', 'counting_distinct', 'counting_total', 'duration', 'presence']:
        sub = [s for s in out_nothink if s['subtask'] == st]
        if not sub: continue
        s = sub[0]
        print(f'\n--- {st} ---')
        print(f'nothink answer: {s["text"]}')

    return out_think, out_nothink


if __name__ == "__main__":
    print("Loading external AudioCaps pool...")
    pool = load_external_pool()
    print(f"External pool size: {len(pool)}")

    if not pool:
        print("ERROR: external pool empty, check TRAIN_JSON")
        sys.exit(1)

    base = os.environ.get("REASONING_BASE", "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v2_fine")
    train_in = f"{base}/metadata/train_metadata.json"
    val_in = f"{base}/metadata/val_metadata.json"
    _tag = os.environ.get("OUT_TAG", "v3cot")
    train_think = f"{base}/sft_mcq_{_tag}_train_think.json"
    train_nothink = f"{base}/sft_mcq_{_tag}_train_nothink.json"
    val_think = f"{base}/sft_mcq_{_tag}_val_think.json"
    val_nothink = f"{base}/sft_mcq_{_tag}_val_nothink.json"

    if os.path.exists(train_in):
        reannotate(train_in, train_think, train_nothink, pool)
    else:
        print(f"Skipping train: {train_in} not found")

    print('\n' + '=' * 60)
    if os.path.exists(val_in):
        reannotate(val_in, val_think, val_nothink, pool)
    else:
        print(f"Skipping val: {val_in} not found")
