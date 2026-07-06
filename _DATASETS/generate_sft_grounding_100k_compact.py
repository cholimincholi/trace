#!/usr/bin/env python3
"""
Convert AudioCapsConcat_100k verbose SFT data to compact format.
Compact: <think><0.0 to 5.0: caption; ...></think>\n<answer>X to Y</answer>
"""
import json
import re

INPUT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/sft_grounding_100k_1per.json"
METADATA_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/metadata/train_metadata.json"
OUTPUT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_100k/sft_grounding_100k_compact.json"


def make_compact_text(segments, answer_str):
    """Build compact <think>...</think><answer>...</answer> text."""
    parts = []
    for seg in segments:
        s = round(seg["concat_start"], 1)
        e = round(seg["concat_end"], 1)
        cap = seg["caption"]
        parts.append(f"{s} to {e}: {cap}")
    think = "<think><" + "; ".join(parts) + "></think>"
    return f"{think}\n<answer>{answer_str}</answer>"


def get_answer_str(text):
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    return m.group(1).strip() if m else None


def main():
    print("Loading 100k verbose data...")
    data = json.load(open(INPUT_PATH))
    samples = data.get('annotation', data) if isinstance(data, dict) else data
    print(f"  {len(samples)} samples")

    print("Loading 100k metadata...")
    metadata = json.load(open(METADATA_PATH))
    print(f"  {len(metadata)} entries")

    import os
    new_samples = []
    skipped = 0

    for s in samples:
        audio_id = os.path.splitext(os.path.basename(s['path']))[0]

        if audio_id not in metadata:
            skipped += 1
            continue

        answer_str = get_answer_str(s['text'])
        if answer_str is None:
            skipped += 1
            continue

        segments = metadata[audio_id]['segments']

        new_text = make_compact_text(segments, answer_str)

        new_samples.append({
            "recipe_id": s['recipe_id'],
            "task": s['task'],
            "is_negative": s.get('is_negative', False),
            "path": s['path'],
            "total_duration": s['total_duration'],
            "Q": s['Q'],
            "text": new_text,
        })

    print(f"Converted {len(new_samples)} samples (skipped {skipped})")
    out = {"annotation": new_samples}
    json.dump(out, open(OUTPUT_PATH, "w"), indent=2, ensure_ascii=False)
    print(f"Saved to {OUTPUT_PATH}")

    print("\nSample:")
    print(new_samples[0]['text'][:200])


if __name__ == "__main__":
    main()
