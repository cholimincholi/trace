"""
Generate temporal reasoning QA data v2.
- Better Q templates (no answer leakage)
- Structured metadata for GPT thinking generation
- Types: ordering, before/after, comparative, counting, repetition (most only)
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)

METADATA_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/metadata/train_metadata.json"
AUDIO_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/audio/train"
OUTPUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2"

with open(METADATA_PATH) as f:
    metadata = json.load(f)


def fmt(t):
    return f"{t:.1f}"


# ============================================================
# Q Templates per task type
# ============================================================

ORDERING_Q = [
    "Find the segment where '{caption}' occurs for the {ordinal} time.",
    "When does '{caption}' appear for the {ordinal} time in this audio?",
    "Locate the {ordinal} instance of '{caption}'.",
    "At what point does '{caption}' show up for the {ordinal} time?",
    "Identify the {ordinal} occurrence of '{caption}' in the audio.",
]

AFTER_Q = [
    "What sound plays right after '{caption}'? Find its time segment.",
    "Which sound follows '{caption}'? Locate its segment.",
    "Find the sound that comes immediately after '{caption}'.",
    "What do you hear right after '{caption}' ends?",
    "Identify the next sound after '{caption}' in the audio.",
]

BEFORE_Q = [
    "What sound plays right before '{caption}'? Find its time segment.",
    "Which sound comes immediately before '{caption}'? Locate it.",
    "Find the sound that directly precedes '{caption}'.",
    "What can you hear just before '{caption}' starts?",
    "Identify the sound that occurs right before '{caption}'.",
]

COMPARATIVE_LONGER_Q = [
    "Between '{cap_a}' and '{cap_b}', which lasts longer? Find its segment.",
    "Which is longer in duration: '{cap_a}' or '{cap_b}'? Identify the segment.",
    "Compare '{cap_a}' and '{cap_b}' — which one takes up more time?",
    "Of '{cap_a}' and '{cap_b}', which has a longer duration? Locate it.",
    "Which segment runs longer — '{cap_a}' or '{cap_b}'?",
]

COMPARATIVE_SHORTER_Q = [
    "Between '{cap_a}' and '{cap_b}', which is shorter? Find its segment.",
    "Which has a shorter duration: '{cap_a}' or '{cap_b}'? Identify the segment.",
    "Compare '{cap_a}' and '{cap_b}' — which one is briefer?",
    "Of '{cap_a}' and '{cap_b}', which takes up less time? Locate it.",
    "Which segment is shorter — '{cap_a}' or '{cap_b}'?",
]

COUNTING_Q = [
    "'{caption}' appears {count} times in this audio. Find the {which} occurrence.",
    "'{caption}' occurs {count} times. Locate the {which} segment.",
    "You can hear '{caption}' {count} times in this audio. When is the {which} instance?",
    "'{caption}' shows up {count} times. Identify the {which} time it plays.",
    "There are {count} instances of '{caption}' in this audio. Find the {which} one.",
]

REPETITION_FIRST_Q = [
    "Which sound repeats the most in this audio? Find its first occurrence.",
    "What sound appears most often? Find when it first shows up.",
    "Find the first segment of whichever sound is heard the most times.",
    "Identify the most frequently recurring sound and locate its first appearance.",
    "Which audio event occurs most often? Find where it first begins.",
]

REPETITION_LAST_Q = [
    "Which sound repeats the most in this audio? Find its last occurrence.",
    "What sound appears most often? Find when it last shows up.",
    "Find the last segment of whichever sound is heard the most times.",
    "Identify the most frequently recurring sound and locate its final appearance.",
    "Which audio event occurs most often? Find where it last appears.",
]


# ============================================================
# Generators — output structured data for GPT
# ============================================================

def make_entry(recipe_id, task, reasoning_type, concat_id, total_duration, q, answer_start, answer_end, segments_info):
    """Create a structured entry with metadata for GPT thinking generation."""
    return {
        "recipe_id": recipe_id,
        "task": task,
        "reasoning_type": reasoning_type,
        "is_negative": False,
        "path": f"{AUDIO_DIR}/{concat_id}.wav",
        "total_duration": total_duration,
        "Q": q,
        "answer": f"{fmt(answer_start)} to {fmt(answer_end)}",
        "segments_info": segments_info,  # full audio context for GPT
    }


def segments_to_info(segments):
    """Convert segments to a list of dicts for GPT context."""
    return [
        {"caption": s["caption"], "start": round(s["concat_start"], 1), "end": round(s["concat_end"], 1)}
        for s in segments
    ]


def generate_ordering(concat_id, info):
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)
    seg_info = segments_to_info(segments)
    results = []

    for cap, count in cap_counter.items():
        if count < 2:
            continue
        occurrences = [s for s in segments if s["caption"] == cap]

        ordinal_map = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}

        for idx in range(len(occurrences)):
            ordinal = ordinal_map.get(idx + 1, f"{idx+1}th")
            target = occurrences[idx]
            q = random.choice(ORDERING_Q).format(caption=cap, ordinal=ordinal)

            results.append(make_entry(
                recipe_id=f"ordering_{concat_id}_{idx+1}",
                task="temporal_reasoning",
                reasoning_type="ordering",
                concat_id=concat_id,
                total_duration=info["total_duration"],
                q=q,
                answer_start=target["concat_start"],
                answer_end=target["concat_end"],
                segments_info=seg_info,
            ))
    return results


def generate_before_after(concat_id, info):
    segments = info["segments"]
    if len(segments) < 2:
        return []
    seg_info = segments_to_info(segments)
    results = []

    for i, seg in enumerate(segments):
        # After
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            q = random.choice(AFTER_Q).format(caption=seg["caption"])
            results.append(make_entry(
                recipe_id=f"after_{concat_id}_{i}",
                task="temporal_reasoning",
                reasoning_type="before_after",
                concat_id=concat_id,
                total_duration=info["total_duration"],
                q=q,
                answer_start=next_seg["concat_start"],
                answer_end=next_seg["concat_end"],
                segments_info=seg_info,
            ))

        # Before
        if i > 0:
            prev_seg = segments[i - 1]
            q = random.choice(BEFORE_Q).format(caption=seg["caption"])
            results.append(make_entry(
                recipe_id=f"before_{concat_id}_{i}",
                task="temporal_reasoning",
                reasoning_type="before_after",
                concat_id=concat_id,
                total_duration=info["total_duration"],
                q=q,
                answer_start=prev_seg["concat_start"],
                answer_end=prev_seg["concat_end"],
                segments_info=seg_info,
            ))

    return results


def generate_comparative(concat_id, info):
    segments = info["segments"]
    if len(segments) < 2:
        return []
    seg_info = segments_to_info(segments)
    results = []

    indices = list(range(len(segments)))
    pairs = []
    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            if segments[i]["caption"] != segments[j]["caption"]:
                pairs.append((i, j))

    random.shuffle(pairs)
    pairs = pairs[:2]

    for i, j in pairs:
        seg_a, seg_b = segments[i], segments[j]
        dur_a = seg_a["concat_end"] - seg_a["concat_start"]
        dur_b = seg_b["concat_end"] - seg_b["concat_start"]

        if abs(dur_a - dur_b) < 0.5:
            continue

        if dur_a > dur_b:
            longer, shorter = seg_a, seg_b
        else:
            longer, shorter = seg_b, seg_a

        # Longer
        q = random.choice(COMPARATIVE_LONGER_Q).format(
            cap_a=seg_a["caption"], cap_b=seg_b["caption"]
        )
        results.append(make_entry(
            recipe_id=f"comparative_longer_{concat_id}_{i}_{j}",
            task="temporal_reasoning",
            reasoning_type="comparative",
            concat_id=concat_id,
            total_duration=info["total_duration"],
            q=q,
            answer_start=longer["concat_start"],
            answer_end=longer["concat_end"],
            segments_info=seg_info,
        ))

        # Shorter
        q = random.choice(COMPARATIVE_SHORTER_Q).format(
            cap_a=seg_a["caption"], cap_b=seg_b["caption"]
        )
        results.append(make_entry(
            recipe_id=f"comparative_shorter_{concat_id}_{i}_{j}",
            task="temporal_reasoning",
            reasoning_type="comparative",
            concat_id=concat_id,
            total_duration=info["total_duration"],
            q=q,
            answer_start=shorter["concat_start"],
            answer_end=shorter["concat_end"],
            segments_info=seg_info,
        ))

    return results


def generate_counting(concat_id, info):
    """Tell the count, ask for a specific occurrence (first, second, last, etc.)."""
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)
    seg_info = segments_to_info(segments)
    results = []

    ordinal_map = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}

    for cap, count in cap_counter.items():
        if count < 2:
            continue
        occurrences = [s for s in segments if s["caption"] == cap]

        for idx in range(len(occurrences)):
            target = occurrences[idx]

            # which occurrence to ask for
            if idx == len(occurrences) - 1:
                which = "last"
            else:
                which = ordinal_map.get(idx + 1, f"{idx+1}th")

            q = random.choice(COUNTING_Q).format(caption=cap, count=count, which=which)
            results.append(make_entry(
                recipe_id=f"counting_{concat_id}_{cap[:20]}_{idx}",
                task="temporal_reasoning",
                reasoning_type="counting",
                concat_id=concat_id,
                total_duration=info["total_duration"],
                q=q,
                answer_start=target["concat_start"],
                answer_end=target["concat_end"],
                segments_info=seg_info,
            ))

    return results


def generate_repetition(concat_id, info):
    """Most repeated sound — first and last occurrence only (no least)."""
    segments = info["segments"]
    captions = [s["caption"] for s in segments]
    cap_counter = Counter(captions)
    seg_info = segments_to_info(segments)

    if len(cap_counter) < 2:
        return []
    counts = list(cap_counter.values())
    if max(counts) < 2:
        return []

    results = []
    most_cap = max(cap_counter, key=cap_counter.get)
    most_occs = [s for s in segments if s["caption"] == most_cap]

    # First occurrence
    target_first = most_occs[0]
    q = random.choice(REPETITION_FIRST_Q)
    results.append(make_entry(
        recipe_id=f"repetition_most_first_{concat_id}",
        task="temporal_reasoning",
        reasoning_type="repetition",
        concat_id=concat_id,
        total_duration=info["total_duration"],
        q=q,
        answer_start=target_first["concat_start"],
        answer_end=target_first["concat_end"],
        segments_info=seg_info,
    ))

    # Last occurrence
    target_last = most_occs[-1]
    q = random.choice(REPETITION_LAST_Q)
    results.append(make_entry(
        recipe_id=f"repetition_most_last_{concat_id}",
        task="temporal_reasoning",
        reasoning_type="repetition",
        concat_id=concat_id,
        total_duration=info["total_duration"],
        q=q,
        answer_start=target_last["concat_start"],
        answer_end=target_last["concat_end"],
        segments_info=seg_info,
    ))

    return results


# ============================================================
# Main generation
# ============================================================

all_results = []
type_counts = defaultdict(int)

for concat_id, info in metadata.items():
    ordering = generate_ordering(concat_id, info)
    before_after = generate_before_after(concat_id, info)
    comparative = generate_comparative(concat_id, info)
    counting = generate_counting(concat_id, info)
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

# Downsample to ~50k
by_type = defaultdict(list)
for r in all_results:
    by_type[r["reasoning_type"]].append(r)

targets = {
    "before_after": 15000,
    "comparative": 15000,
    "repetition": None,  # all
    "ordering": None,     # all
    "counting": None,     # all
}

sampled = []
for t, target in targets.items():
    pool = by_type[t]
    if target is None or len(pool) <= target:
        sampled.extend(pool)
        print(f"  {t}: {len(pool)} (all)")
    else:
        s = random.sample(pool, target)
        sampled.extend(s)
        print(f"  {t}: {target} (sampled from {len(pool)})")

random.shuffle(sampled)
print(f"\nSampled total: {len(sampled)}")

# Save
output = {"annotation": sampled}
out_path = f"{OUTPUT_DIR}/temporal_reasoning_v2_50k.json"
with open(out_path, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"Saved to {out_path}")

# Show examples
print("\n=== Sample per type ===")
shown = set()
for r in sampled:
    t = r["reasoning_type"]
    if t not in shown:
        shown.add(t)
        print(f"\n--- {t} ---")
        print(f"Q: {r['Q']}")
        print(f"Answer: {r['answer']}")
        print(f"Segments: {json.dumps(r['segments_info'], ensure_ascii=False)[:300]}")
    if len(shown) == 5:
        break
