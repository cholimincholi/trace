#!/usr/bin/env python3
"""
Build SFT v5 annotation JSON for AudioCapsConcat_v4 + Qwen-72B think labels.
Think SFT format: <think>{reasoning}</think><answer>X to Y</answer>
For repeat mode (multi-span): <think>{reasoning}</think><answer>X1 to Y1, X2 to Y2</answer>

Usage:
    python build_sft_v5.py \
        --metadata AudioCapsConcat_v4/metadata/train_metadata.json \
        --thinks   AudioCapsConcat_v4/sample_thinks.json \
        --output   AudioCapsConcat_v4/sft_v5_think_30k.json
"""
import argparse
import json
import os
import random

Q_TEMPLATES = [
    "At what time does '{event}' happen?",
    "When does '{event}' occur in the audio?",
    "At what time can '{event}' be heard?",
    "When can you hear '{event}'?",
    "Find the moment when '{event}' occurs.",
    "Locate '{event}' in the audio. When does it happen?",
]

Q_TEMPLATES_MULTI = [
    "At what times does '{event}' occur in the audio?",
    "When can '{event}' be heard? List all occurrences.",
    "Find all moments when '{event}' happens.",
    "At what times can '{event}' be heard?",
]


def make_answer_str(answer_start, answer_end) -> str:
    if isinstance(answer_start, list):
        spans = [f"{s} to {e}" for s, e in zip(answer_start, answer_end)]
        return ", ".join(spans)
    return f"{answer_start} to {answer_end}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str,
                        default="AudioCapsConcat_v4/metadata/train_metadata.json")
    parser.add_argument("--thinks", type=str,
                        default="AudioCapsConcat_v4/sample_thinks.json")
    parser.add_argument("--output", type=str,
                        default="AudioCapsConcat_v4/sft_v5_think_30k.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    print(f"Loading metadata from {args.metadata}...")
    records = json.load(open(args.metadata))
    print(f"  {len(records)} records")

    print(f"Loading thinks from {args.thinks}...")
    thinks = json.load(open(args.thinks))
    print(f"  {len(thinks)} think entries")

    samples = []
    skipped_no_success = 0
    skipped_no_audio = 0
    skipped_no_think = 0
    skipped_err_think = 0

    for rec in records:
        if not rec.get("success", False):
            skipped_no_success += 1
            continue

        audio_path = os.path.abspath(rec["audio_path"])
        if not os.path.exists(audio_path):
            skipped_no_audio += 1
            continue

        sample_id = rec["sample_id"]
        think_entry = thinks.get(str(sample_id))
        if not think_entry:
            skipped_no_think += 1
            continue

        think_text = think_entry.get("think", "").strip()
        if not think_text or think_text.startswith("__ERROR__"):
            skipped_err_think += 1
            continue

        query        = rec["query"]
        answer_start = rec["answer_start"]
        answer_end   = rec["answer_end"]
        total_dur    = rec["total_duration"]
        mode         = rec.get("mode", "single")

        is_multi = isinstance(answer_start, list)
        tmpl = rng.choice(Q_TEMPLATES_MULTI if is_multi else Q_TEMPLATES)
        question = tmpl.format(event=query)
        answer_str = make_answer_str(answer_start, answer_end)

        text = f"<think>{think_text}</think><answer>{answer_str}</answer>"

        samples.append({
            "recipe_id":      f"grounding_v5_{sample_id}",
            "task":           "grounding",
            "is_negative":    False,
            "path":           audio_path,
            "total_duration": total_dur,
            "Q":              question,
            "text":           text,
            "mode":           mode,
        })

    rng.shuffle(samples)

    print(f"Generated {len(samples)} samples")
    print(f"Skipped:")
    print(f"  no success:  {skipped_no_success}")
    print(f"  no audio:    {skipped_no_audio}")
    print(f"  no think:    {skipped_no_think}")
    print(f"  error think: {skipped_err_think}")

    from collections import Counter
    modes = Counter(s["mode"] for s in samples)
    multi = sum(1 for s in samples if "," in s["text"].split("</think>")[-1])
    print(f"Mode dist:   {dict(modes)}")
    print(f"Multi-span:  {multi}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out = {"annotation": samples}
    json.dump(out, open(args.output, "w"), indent=2, ensure_ascii=False)
    print(f"Saved → {args.output}")
    print(f"\nSample 1:\n{json.dumps(samples[0], indent=2, ensure_ascii=False)[:600]}")
    print(f"\nSample 2 (mode={samples[1]['mode']}):\n{json.dumps(samples[1], indent=2, ensure_ascii=False)[:600]}")


if __name__ == "__main__":
    main()
