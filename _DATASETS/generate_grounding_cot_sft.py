#!/usr/bin/env python3
"""
Generate grounding CoT SFT JSON directly from AudioCapsConcat metadata.
(Merged: generate_instructions.py grounding logic + convert_instructions_to_cot_sft.py)

Pipeline:  metadata → this script → cot_sft_grounding_{N}.json

Usage:
    python generate_grounding_cot_sft.py \
        --base_dir AudioCapsConcat/grounding \
        --output_dir AudioCapsConcat/grounding \
        --num_samples 5000 \
        --seed 42
"""

import argparse
import json
import os
import re
import random
from collections import defaultdict


# ─── Q/A Templates ───────────────────────────────────────────────────────────

GROUNDING_Q = [
    "When does '{}' occur in the audio?",
    "At what time does '{}' happen?",
    "Identify the time segment where '{}' is present.",
]
GROUNDING_A = [
    "The given query occurs from {} - {} seconds.",
    "The given query happens at {} - {} seconds.",
    "The given query is present from {} - {} seconds.",
]


# ─── Helpers ─────────────────────────────────────────────────────────────────

def strip_suffix(caption):
    """Remove duplicate suffix like ' (2)', ' (3)' from caption."""
    return re.sub(r'\s*\(\d+\)$', '', caption)


def find_long_groups(segments):
    """Find groups of consecutive segments with gap_before=0 (long moments).
    Returns list of (start_idx, end_idx) tuples for groups of 2+ segments."""
    groups = []
    i = 0
    while i < len(segments):
        j = i + 1
        while j < len(segments) and segments[j]["gap_before"] == 0:
            j += 1
        if j - i >= 2:
            groups.append((i, j))
        i = j
    return groups


def find_repeated_captions(segments):
    """Find captions that appear multiple times. Returns {caption: [seg_indices]}."""
    caption_indices = defaultdict(list)
    for idx, seg in enumerate(segments):
        cap = strip_suffix(seg["caption"])
        caption_indices[cap].append(idx)
    return {cap: indices for cap, indices in caption_indices.items() if len(indices) >= 2}


def build_timeline_str(segments):
    """Build compact timeline: <0.0 to 5.0: caption; ...>"""
    parts = []
    for s in segments:
        sc = strip_suffix(s["caption"])
        ss = round(s["concat_start"], 1)
        se = round(s["concat_end"], 1)
        parts.append(f"{ss} to {se}: {sc}")
    return "<" + "; ".join(parts) + ">"


def format_cot(thought, timestamps):
    """Format as <think>...</think>\n<answer>...</answer>"""
    if len(timestamps) == 1:
        answer_str = f"{timestamps[0][0]} to {timestamps[0][1]}"
    else:
        parts = [f"{s} to {e}" for s, e in timestamps]
        answer_str = ", ".join(parts)
    return f"<think>{thought}</think>\n<answer>{answer_str}</answer>"


# ─── Grounding instruction generation (mode-aware) ──────────────────────────

def gen_grounding_cot(sample_id, metadata, audio_path, rng):
    """Generate a single grounding CoT SFT sample from metadata."""
    segments = metadata["segments"]
    total_dur = metadata["total_duration"]
    mode = metadata.get("mode", "single")

    timeline_str = build_timeline_str(segments)
    qi = rng.randint(0, len(GROUNDING_Q) - 1)
    ai = rng.randint(0, len(GROUNDING_A) - 1)

    if mode == "long":
        groups = find_long_groups(segments)
        if groups:
            start_idx, end_idx = rng.choice(groups)
            group_segs = segments[start_idx:end_idx]
            caps = [strip_suffix(s["caption"]) for s in group_segs]
            merged_cap = " followed by ".join(caps)
            start = round(group_segs[0]["concat_start"], 1)
            end = round(group_segs[-1]["concat_end"], 1)
            timestamps = [[start, end]]

            return {
                "recipe_id": f"grounding_{sample_id}",
                "task": "grounding",
                "is_negative": False,
                "path": audio_path,
                "total_duration": round(total_dur, 1),
                "Q": GROUNDING_Q[qi].format(merged_cap),
                "text": format_cot(timeline_str, timestamps),
            }
        mode = "single"  # fallback

    if mode == "multi":
        repeated = find_repeated_captions(segments)
        if repeated:
            target_cap = rng.choice(list(repeated.keys()))
            target_indices = repeated[target_cap]
            target_segs = [segments[i] for i in target_indices]
            timestamps = [[round(s["concat_start"], 1), round(s["concat_end"], 1)]
                          for s in target_segs]

            return {
                "recipe_id": f"grounding_{sample_id}",
                "task": "grounding",
                "is_negative": False,
                "path": audio_path,
                "total_duration": round(total_dur, 1),
                "Q": GROUNDING_Q[qi].format(target_cap),
                "text": format_cot(timeline_str, timestamps),
            }
        mode = "single"  # fallback

    # single mode (default)
    seg = rng.choice(segments)
    cap = strip_suffix(seg["caption"])
    start = round(seg["concat_start"], 1)
    end = round(seg["concat_end"], 1)
    timestamps = [[start, end]]

    return {
        "recipe_id": f"grounding_{sample_id}",
        "task": "grounding",
        "is_negative": False,
        "path": audio_path,
        "total_duration": round(total_dur, 1),
        "Q": GROUNDING_Q[qi].format(cap),
        "text": format_cot(timeline_str, timestamps),
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def process_split(split, base_dir, output_dir, num_samples, rng):
    meta_path = os.path.join(base_dir, "metadata", f"{split}_metadata.json")
    if not os.path.exists(meta_path):
        print(f"[{split}] metadata not found: {meta_path}")
        return

    with open(meta_path) as f:
        metadata = json.load(f)

    audio_base = os.path.join(os.path.abspath(base_dir), "audio", split)
    results = []

    for sample_id, meta in metadata.items():
        audio_path = os.path.join(audio_base, f"{sample_id}.wav")
        result = gen_grounding_cot(sample_id, meta, audio_path, rng)
        if result is not None:
            results.append(result)

    rng.shuffle(results)

    if num_samples and num_samples < len(results):
        results = results[:num_samples]

    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{num_samples // 1000}k" if num_samples else ""
    out_path = os.path.join(output_dir, f"cot_sft_grounding{suffix}.json")

    with open(out_path, 'w') as f:
        json.dump({"annotation": results}, f, indent=2, ensure_ascii=False)

    print(f"[{split}] {len(results)} samples → {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate grounding CoT SFT JSON from AudioCapsConcat metadata")
    parser.add_argument("--base_dir", required=True,
                        help="Grounding task directory (e.g. AudioCapsConcat/grounding)")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for cot_sft JSON")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of samples (e.g. 5000 for 5k)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", nargs="+", default=["train"])
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print(f"Base dir:    {args.base_dir}")
    print(f"Output dir:  {args.output_dir}")
    print(f"Num samples: {args.num_samples or 'all'}")
    print(f"Seed:        {args.seed}\n")

    for split in args.splits:
        process_split(split, args.base_dir, args.output_dir, args.num_samples, rng)


if __name__ == "__main__":
    main()
