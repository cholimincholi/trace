"""
Generate temporal reasoning QA data from AudioCapsConcat_v2 metadata.
Types: ordering, before/after, comparative, counting, repetition
All outputs: Q + <think>...</think>\n<answer>start to end</answer>
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)

METADATA_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/metadata/train_metadata.json"
AUDIO_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/audio/train"
OUTPUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2"

with open(METADATA_PATH) as f:
    metadata = json.load(f)


def fmt_time(t):
    return f"{t:.1f}"


def build_think_block(segments):
    """Build <think> block listing all segments with timestamps."""
    parts = []
    for seg in segments:
        s, e = fmt_time(seg["concat_start"]), fmt_time(seg["concat_end"])
        parts.append(f"{s} to {e}: {seg['caption']}")
    return "<think><" + "; ".join(parts) + "></think>"


def generate_ordering(concat_id, info):
    """Same sound appears multiple times -> ask for N-th occurrence."""
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)

    results = []
    for cap, count in cap_counter.items():
        if count < 2:
            continue
        # Find all occurrences
        occurrences = [s for s in segments if s["caption"] == cap]
        for idx in range(len(occurrences)):
            ordinal = idx + 1
            if ordinal == 1:
                ordinal_str = "first"
            elif ordinal == 2:
                ordinal_str = "second"
            elif ordinal == 3:
                ordinal_str = "third"
            else:
                ordinal_str = f"{ordinal}th"

            target = occurrences[idx]

            # Build think reasoning
            think = build_think_block(segments)
            reasoning_parts = []
            for i, occ in enumerate(occurrences):
                reasoning_parts.append(
                    f"'{cap}' appears at [{fmt_time(occ['concat_start'])}~{fmt_time(occ['concat_end'])}s] "
                    f"({'first' if i == 0 else 'second' if i == 1 else 'third' if i == 2 else f'{i+1}th'} occurrence)"
                )
            reasoning = ". ".join(reasoning_parts)
            reasoning += f". The question asks for the {ordinal_str} occurrence."

            q_templates = [
                f"When does '{cap}' occur for the {ordinal_str} time?",
                f"Identify the {ordinal_str} occurrence of '{cap}' in the audio.",
                f"At what time does '{cap}' appear for the {ordinal_str} time?",
            ]

            results.append({
                "recipe_id": f"ordering_{concat_id}_{ordinal}",
                "task": "temporal_reasoning",
                "reasoning_type": "ordering",
                "is_negative": False,
                "path": f"{AUDIO_DIR}/{concat_id}.wav",
                "total_duration": info["total_duration"],
                "Q": random.choice(q_templates),
                "text": f"<think>{reasoning}</think>\n<answer>{fmt_time(target['concat_start'])} to {fmt_time(target['concat_end'])}</answer>",
            })
    return results


def generate_before_after(concat_id, info):
    """Ask what comes before/after a given sound."""
    segments = info["segments"]
    if len(segments) < 2:
        return []

    results = []
    for i, seg in enumerate(segments):
        # After: what comes right after this sound?
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            think_reasoning = (
                f"'{seg['caption']}' occurs at [{fmt_time(seg['concat_start'])}~{fmt_time(seg['concat_end'])}s]. "
                f"The next sound after it is '{next_seg['caption']}' at [{fmt_time(next_seg['concat_start'])}~{fmt_time(next_seg['concat_end'])}s]."
            )
            q_templates_after = [
                f"What sound occurs right after '{seg['caption']}'? Identify its time segment.",
                f"Find the time segment of the sound that comes immediately after '{seg['caption']}'.",
            ]
            results.append({
                "recipe_id": f"after_{concat_id}_{i}",
                "task": "temporal_reasoning",
                "reasoning_type": "before_after",
                "is_negative": False,
                "path": f"{AUDIO_DIR}/{concat_id}.wav",
                "total_duration": info["total_duration"],
                "Q": random.choice(q_templates_after),
                "text": f"<think>{think_reasoning}</think>\n<answer>{fmt_time(next_seg['concat_start'])} to {fmt_time(next_seg['concat_end'])}</answer>",
            })

        # Before: what comes right before this sound?
        if i > 0:
            prev_seg = segments[i - 1]
            think_reasoning = (
                f"'{seg['caption']}' occurs at [{fmt_time(seg['concat_start'])}~{fmt_time(seg['concat_end'])}s]. "
                f"The sound right before it is '{prev_seg['caption']}' at [{fmt_time(prev_seg['concat_start'])}~{fmt_time(prev_seg['concat_end'])}s]."
            )
            q_templates_before = [
                f"What sound occurs right before '{seg['caption']}'? Identify its time segment.",
                f"Find the time segment of the sound that comes immediately before '{seg['caption']}'.",
            ]
            results.append({
                "recipe_id": f"before_{concat_id}_{i}",
                "task": "temporal_reasoning",
                "reasoning_type": "before_after",
                "is_negative": False,
                "path": f"{AUDIO_DIR}/{concat_id}.wav",
                "total_duration": info["total_duration"],
                "Q": random.choice(q_templates_before),
                "text": f"<think>{think_reasoning}</think>\n<answer>{fmt_time(prev_seg['concat_start'])} to {fmt_time(prev_seg['concat_end'])}</answer>",
            })

    return results


def generate_comparative(concat_id, info):
    """Compare durations of two different sounds."""
    segments = info["segments"]
    if len(segments) < 2:
        return []

    results = []
    # Pick random pairs (limit to avoid too many per concat)
    indices = list(range(len(segments)))
    pairs = []
    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            if segments[i]["caption"] != segments[j]["caption"]:
                pairs.append((i, j))

    random.shuffle(pairs)
    pairs = pairs[:2]  # max 2 per concat

    for i, j in pairs:
        seg_a, seg_b = segments[i], segments[j]
        dur_a = seg_a["concat_end"] - seg_a["concat_start"]
        dur_b = seg_b["concat_end"] - seg_b["concat_start"]

        if abs(dur_a - dur_b) < 0.5:
            continue  # too similar, skip

        if dur_a > dur_b:
            longer, shorter = seg_a, seg_b
            longer_dur, shorter_dur = dur_a, dur_b
        else:
            longer, shorter = seg_b, seg_a
            longer_dur, shorter_dur = dur_b, dur_a

        # Longer question
        think_reasoning = (
            f"'{seg_a['caption']}' lasts from [{fmt_time(seg_a['concat_start'])}~{fmt_time(seg_a['concat_end'])}s] ({fmt_time(dur_a)}s). "
            f"'{seg_b['caption']}' lasts from [{fmt_time(seg_b['concat_start'])}~{fmt_time(seg_b['concat_end'])}s] ({fmt_time(dur_b)}s). "
            f"'{longer['caption']}' is longer ({fmt_time(longer_dur)}s vs {fmt_time(shorter_dur)}s)."
        )
        q_templates = [
            f"Between '{seg_a['caption']}' and '{seg_b['caption']}', which one lasts longer? Identify its time segment.",
            f"Which sound has a longer duration, '{seg_a['caption']}' or '{seg_b['caption']}'? Find its time segment.",
        ]
        results.append({
            "recipe_id": f"comparative_longer_{concat_id}_{i}_{j}",
            "task": "temporal_reasoning",
            "reasoning_type": "comparative",
            "is_negative": False,
            "path": f"{AUDIO_DIR}/{concat_id}.wav",
            "total_duration": info["total_duration"],
            "Q": random.choice(q_templates),
            "text": f"<think>{think_reasoning}</think>\n<answer>{fmt_time(longer['concat_start'])} to {fmt_time(longer['concat_end'])}</answer>",
        })

        # Shorter question
        think_reasoning_short = (
            f"'{seg_a['caption']}' lasts from [{fmt_time(seg_a['concat_start'])}~{fmt_time(seg_a['concat_end'])}s] ({fmt_time(dur_a)}s). "
            f"'{seg_b['caption']}' lasts from [{fmt_time(seg_b['concat_start'])}~{fmt_time(seg_b['concat_end'])}s] ({fmt_time(dur_b)}s). "
            f"'{shorter['caption']}' is shorter ({fmt_time(shorter_dur)}s vs {fmt_time(longer_dur)}s)."
        )
        q_templates_short = [
            f"Between '{seg_a['caption']}' and '{seg_b['caption']}', which one is shorter? Identify its time segment.",
            f"Which sound has a shorter duration, '{seg_a['caption']}' or '{seg_b['caption']}'? Find its time segment.",
        ]
        results.append({
            "recipe_id": f"comparative_shorter_{concat_id}_{i}_{j}",
            "task": "temporal_reasoning",
            "reasoning_type": "comparative",
            "is_negative": False,
            "path": f"{AUDIO_DIR}/{concat_id}.wav",
            "total_duration": info["total_duration"],
            "Q": random.choice(q_templates_short),
            "text": f"<think>{think_reasoning_short}</think>\n<answer>{fmt_time(shorter['concat_start'])} to {fmt_time(shorter['concat_end'])}</answer>",
        })

    return results


def generate_counting(concat_id, info):
    """Count occurrences of a sound and ask for the last one."""
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)

    results = []
    for cap, count in cap_counter.items():
        if count < 2:
            continue
        occurrences = [s for s in segments if s["caption"] == cap]

        # Ask for last occurrence
        target = occurrences[-1]
        think_reasoning = (
            f"'{cap}' appears {count} times in total: "
            + ", ".join(
                f"[{fmt_time(o['concat_start'])}~{fmt_time(o['concat_end'])}s]"
                for o in occurrences
            )
            + f". The last occurrence is at [{fmt_time(target['concat_start'])}~{fmt_time(target['concat_end'])}s]."
        )
        q_templates = [
            f"'{cap}' appears {count} times in this audio. Identify the time segment of the last occurrence.",
            f"Find the last occurrence of '{cap}' in the audio.",
        ]
        results.append({
            "recipe_id": f"counting_{concat_id}_{cap[:20]}",
            "task": "temporal_reasoning",
            "reasoning_type": "counting",
            "is_negative": False,
            "path": f"{AUDIO_DIR}/{concat_id}.wav",
            "total_duration": info["total_duration"],
            "Q": random.choice(q_templates),
            "text": f"<think>{think_reasoning}</think>\n<answer>{fmt_time(target['concat_start'])} to {fmt_time(target['concat_end'])}</answer>",
        })

    return results


def generate_repetition(concat_id, info):
    """Find the most/least repeated sound and return its first/last segment."""
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)

    # Need at least 2 different sounds with different counts, or one repeated
    if len(cap_counter) < 2:
        return []

    counts = list(cap_counter.values())
    if max(counts) < 2:
        return []  # nothing repeated

    results = []

    # Build count summary for think
    count_lines = []
    for cap, count in cap_counter.items():
        occurrences = [s for s in segments if s["caption"] == cap]
        segs_str = ", ".join(
            f"[{fmt_time(o['concat_start'])}~{fmt_time(o['concat_end'])}s]"
            for o in occurrences
        )
        count_lines.append((cap, count, occurrences, segs_str))

    # Sort by count descending
    count_lines.sort(key=lambda x: -x[1])

    # Most repeated → first occurrence
    most_cap, most_count, most_occs, most_segs = count_lines[0]
    target_first = most_occs[0]

    think_parts = []
    for cap, count, _, segs_str in count_lines:
        think_parts.append(f"'{cap}': {count} time(s) at {segs_str}")
    think_summary = ". ".join(think_parts)

    think_reasoning_first = (
        f"{think_summary}. "
        f"The most repeated sound is '{most_cap}' with {most_count} occurrences. "
        f"Its first occurrence is at [{fmt_time(target_first['concat_start'])}~{fmt_time(target_first['concat_end'])}s]."
    )
    q_templates_first = [
        "Which sound is repeated the most? Identify the time segment of its first occurrence.",
        "Find the first occurrence of the most frequently repeated sound.",
    ]
    results.append({
        "recipe_id": f"repetition_most_first_{concat_id}",
        "task": "temporal_reasoning",
        "reasoning_type": "repetition",
        "is_negative": False,
        "path": f"{AUDIO_DIR}/{concat_id}.wav",
        "total_duration": info["total_duration"],
        "Q": random.choice(q_templates_first),
        "text": f"<think>{think_reasoning_first}</think>\n<answer>{fmt_time(target_first['concat_start'])} to {fmt_time(target_first['concat_end'])}</answer>",
    })

    # Most repeated → last occurrence
    target_last = most_occs[-1]
    think_reasoning_last = (
        f"{think_summary}. "
        f"The most repeated sound is '{most_cap}' with {most_count} occurrences. "
        f"Its last occurrence is at [{fmt_time(target_last['concat_start'])}~{fmt_time(target_last['concat_end'])}s]."
    )
    q_templates_last = [
        "Which sound is repeated the most? Identify the time segment of its last occurrence.",
        "Find the last occurrence of the most frequently repeated sound.",
    ]
    results.append({
        "recipe_id": f"repetition_most_last_{concat_id}",
        "task": "temporal_reasoning",
        "reasoning_type": "repetition",
        "is_negative": False,
        "path": f"{AUDIO_DIR}/{concat_id}.wav",
        "total_duration": info["total_duration"],
        "Q": random.choice(q_templates_last),
        "text": f"<think>{think_reasoning_last}</think>\n<answer>{fmt_time(target_last['concat_start'])} to {fmt_time(target_last['concat_end'])}</answer>",
    })

    # Least repeated (only if there's a sound with count=1 vs repeated sounds)
    least_entries = [x for x in count_lines if x[1] == 1]
    if least_entries:
        least_cap, _, least_occs, _ = random.choice(least_entries)
        target_least = least_occs[0]
        think_reasoning_least = (
            f"{think_summary}. "
            f"The least repeated sound (appearing only once) is '{least_cap}' "
            f"at [{fmt_time(target_least['concat_start'])}~{fmt_time(target_least['concat_end'])}s]."
        )
        q_templates_least = [
            "Which sound appears the fewest times? Identify its time segment.",
            "Find the time segment of the least frequently occurring sound.",
        ]
        results.append({
            "recipe_id": f"repetition_least_{concat_id}",
            "task": "temporal_reasoning",
            "reasoning_type": "repetition",
            "is_negative": False,
            "path": f"{AUDIO_DIR}/{concat_id}.wav",
            "total_duration": info["total_duration"],
            "Q": random.choice(q_templates_least),
            "text": f"<think>{think_reasoning_least}</think>\n<answer>{fmt_time(target_least['concat_start'])} to {fmt_time(target_least['concat_end'])}</answer>",
        })

    return results


# Generate all
all_results = []
type_counts = defaultdict(int)

for concat_id, info in metadata.items():
    # 1순위: ordering, before/after
    ordering = generate_ordering(concat_id, info)
    before_after = generate_before_after(concat_id, info)

    # 2순위: comparative, counting
    comparative = generate_comparative(concat_id, info)
    counting = generate_counting(concat_id, info)

    # 3순위: repetition
    repetition = generate_repetition(concat_id, info)

    for r in ordering:
        type_counts["ordering"] += 1
    for r in before_after:
        type_counts["before_after"] += 1
    for r in comparative:
        type_counts["comparative"] += 1
    for r in counting:
        type_counts["counting"] += 1
    for r in repetition:
        type_counts["repetition"] += 1

    all_results.extend(ordering + before_after + comparative + counting + repetition)

random.shuffle(all_results)

print(f"Total generated: {len(all_results)}")
print(f"\nBy type:")
for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"  {t}: {c}")

# Show samples
print("\n=== Sample per type ===")
shown = set()
for r in all_results:
    t = r["reasoning_type"]
    if t not in shown:
        shown.add(t)
        print(f"\n--- {t} ---")
        print(f"Q: {r['Q']}")
        print(f"A: {r['text']}")
    if len(shown) == 5:
        break

# Save
output = {"annotation": all_results}
out_path = f"{OUTPUT_DIR}/temporal_reasoning_all.json"
with open(out_path, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved to {out_path}")
