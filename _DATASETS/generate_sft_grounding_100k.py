#!/usr/bin/env python3
"""
Convert AudioCapsConcat_100k grounding annotations to SFT format.
Each event in each audio becomes one training sample.
Format matches cot_sft_grounding_15k_rewritten.json.
"""
import json
import random
import os
from pathlib import Path

AUDIO_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/audio/train"
METADATA_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/metadata/train_metadata.json"
GROUNDING_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/train_grounding/grounding_captions.json"
OUTPUT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/sft_grounding_100k.json"

Q_TEMPLATES = [
    "At what time does '{event}' happen?",
    "When does '{event}' occur in the audio?",
    "At what time can '{event}' be heard?",
    "When can you hear '{event}'?",
]

def make_think_text(segments, target_event, target_start, target_end):
    """Build <think>...</think><answer>...</answer> text."""
    # Build context listing all sounds
    n = len(segments)
    parts = []
    for i, seg in enumerate(segments):
        cap = seg["caption"]
        s = round(seg["concat_start"], 1)
        e = round(seg["concat_end"], 1)
        if i == 0:
            parts.append(f'"{cap}" is heard from [{s} to {e}s]')
        elif i == n - 1:
            parts.append(f'lastly, "{cap}" is heard from [{s} to {e}s]')
        else:
            parts.append(f'"{cap}" is heard from [{s} to {e}s]')

    if len(parts) == 1:
        context = f'In this audio, {parts[0]}.'
    elif len(parts) == 2:
        context = f'In this audio, {parts[0]}. Then, {parts[1]}.'
    else:
        mid = ". Following that, ".join(parts[1:-1])
        context = f'Throughout this audio, I can identify several distinct sounds. First, {parts[0]}. Following that, {mid}. {parts[-1].capitalize()}.'

    target_text = f'The target sound "{target_event}" appears at [{target_start} to {target_end}s].'
    think = f"<think>{context} {target_text}</think>"
    answer = f"<answer>{target_start} to {target_end}</answer>"
    return f"{think}\n{answer}"


def main():
    print("Loading metadata...")
    metadata = json.load(open(METADATA_PATH))
    print(f"  {len(metadata)} entries")

    print("Loading grounding captions...")
    grounding = json.load(open(GROUNDING_PATH))
    print(f"  {len(grounding)} entries")

    rng = random.Random(42)
    samples = []
    skipped = 0

    for sample_id, meta in metadata.items():
        audio_path = os.path.join(AUDIO_DIR, f"{sample_id}.wav")
        if not os.path.exists(audio_path):
            skipped += 1
            continue

        segments = meta["segments"]
        total_duration = meta["total_duration"]

        # Each event becomes one training sample
        for seg in segments:
            target_event = seg["caption"]
            target_start = round(seg["concat_start"], 1)
            target_end = round(seg["concat_end"], 1)

            q_tmpl = rng.choice(Q_TEMPLATES)
            question = q_tmpl.format(event=target_event)

            text = make_think_text(segments, target_event, target_start, target_end)

            samples.append({
                "recipe_id": f"grounding_{sample_id}_{target_start}",
                "task": "grounding",
                "is_negative": False,
                "path": audio_path,
                "total_duration": total_duration,
                "Q": question,
                "text": text,
            })

    rng.shuffle(samples)
    print(f"Generated {len(samples)} samples (skipped {skipped} missing audio)")

    print(f"Saving to {OUTPUT_PATH}...")
    json.dump(samples, open(OUTPUT_PATH, "w"), indent=2, ensure_ascii=False)
    print("Done!")
    print(f"Sample:\n{json.dumps(samples[0], indent=2, ensure_ascii=False)[:500]}")


if __name__ == "__main__":
    main()
