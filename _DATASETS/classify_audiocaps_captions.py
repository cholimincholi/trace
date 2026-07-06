#!/usr/bin/env python3
"""
Classify AudioCaps captions by temporal structure.

Categories:
  - sequential:     Time-ordered events ("then", "followed by", etc.) — crop UNSAFE
  - multi_listed:   Multiple events listed ambiguously — crop UNCERTAIN
  - simultaneous:   Concurrent events ("while", "as", "in the background") — crop SAFE
  - single_with_bg: Main event + background mention — crop SAFE
  - single_pure:    Single event description — crop SAFE

Usage:
    python classify_audiocaps_captions.py \
        --input annotation/train.json \
        --output annotation/train_classified.json
"""

import argparse
import json
import re
from collections import Counter


# ─── Classification keywords ────────────────────────────────────

SEQUENTIAL_KW = [
    "then ", "and then ", "followed by", "after that", "after which",
    "before ", "subsequently", "begins to", "starts to",
    "leads to", "transitions to", "turns into",
]

SIMULTANEOUS_KW = [
    "while ", "as a ", "as the ", "as an ", "during ",
    "in the background", "in the distance", "in the foreground",
    "along with", "accompanied by", "at the same time",
    "simultaneously", "can hear",
]

BACKGROUND_KW = [
    "with ", "nearby", "background", "far away", "distant",
]


def classify_caption(caption: str) -> str:
    """Classify a single caption into temporal category."""
    cap = caption.lower()

    # 1. Sequential: explicit temporal ordering
    for kw in SEQUENTIAL_KW:
        if kw in cap:
            return "sequential"

    # 2. Simultaneous: explicit concurrent events
    for kw in SIMULTANEOUS_KW:
        if kw in cap:
            return "simultaneous"

    # 3. Multi-listed: multiple events, unclear timing
    #    (2+ commas with 'and', or 2+ 'and')
    if (cap.count(",") >= 2 and " and " in cap) or cap.count(" and ") >= 2:
        return "multi_listed"

    # 4. Single with background context
    for kw in BACKGROUND_KW:
        if kw in cap:
            return "single_with_bg"

    # 5. Single pure event
    return "single_pure"


def is_crop_safe(caption_type: str) -> bool:
    """Whether this caption type is safe for random cropping."""
    return caption_type in ("single_pure", "simultaneous", "single_with_bg")


def main():
    parser = argparse.ArgumentParser(description="Classify AudioCaps captions by temporal structure")
    parser.add_argument("--input", required=True, help="Input annotation JSON")
    parser.add_argument("--output", required=True, help="Output classified JSON")
    args = parser.parse_args()

    with open(args.input) as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} annotations from {args.input}")

    # Classify each annotation
    counts = Counter()
    safe_count = 0
    for ann in annotations:
        caption_type = classify_caption(ann["caption"])
        ann["caption_type"] = caption_type
        ann["crop_safe"] = is_crop_safe(caption_type)
        counts[caption_type] += 1
        if ann["crop_safe"]:
            safe_count += 1

    # Report
    total = len(annotations)
    print(f"\n{'Category':<20} {'Count':>6} {'Pct':>6}  Crop Safe")
    print("-" * 50)
    for cat in ["single_pure", "simultaneous", "single_with_bg", "multi_listed", "sequential"]:
        n = counts[cat]
        safe = "YES" if is_crop_safe(cat) else "NO"
        print(f"  {cat:<18} {n:>6} {n/total*100:>5.1f}%  {safe}")
    print("-" * 50)
    print(f"  {'TOTAL':<18} {total:>6}")
    print(f"  {'Crop-safe':<18} {safe_count:>6} {safe_count/total*100:>5.1f}%")
    print(f"  {'Crop-unsafe':<18} {total - safe_count:>6} {(total-safe_count)/total*100:>5.1f}%")

    # Save
    with open(args.output, "w") as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
