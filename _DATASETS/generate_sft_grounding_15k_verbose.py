#!/usr/bin/env python3
"""
Convert AudioCapsConcat_v2 15k compact SFT data to verbose format.
Same audio/Q/answer, but think text replaced with verbose style (like 100k).
"""
import json
import re
import os

INPUT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/cot_sft_grounding_15k.json"
METADATA_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/metadata/train_metadata.json"
OUTPUT_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/sft_grounding_15k_verbose.json"


def make_think_text(segments, target_event, target_start, target_end):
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


def parse_answer(text):
    """Extract all start/end spans from answer tag. Returns list of (start, end)."""
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if not m:
        return None
    answer_str = m.group(1).strip()
    spans = []
    for part in answer_str.split(','):
        part = part.strip()
        pm = re.match(r'([\d.]+)\s*to\s*([\d.]+)', part)
        if pm:
            spans.append((float(pm.group(1)), float(pm.group(2))))
    return spans if spans else None


def get_answer_str(text):
    """Return raw answer content."""
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    return m.group(1).strip() if m else None


def main():
    print("Loading 15k compact data...")
    data = json.load(open(INPUT_PATH))
    samples = data.get('annotation', data) if isinstance(data, dict) else data
    print(f"  {len(samples)} samples")

    print("Loading v2 metadata...")
    metadata = json.load(open(METADATA_PATH))
    print(f"  {len(metadata)} entries")

    new_samples = []
    skipped = 0

    for s in samples:
        # Extract audio id from path
        path = s['path']
        audio_id = os.path.splitext(os.path.basename(path))[0]  # e.g. concat_00955

        if audio_id not in metadata:
            skipped += 1
            continue

        # Get answer timestamps
        spans = parse_answer(s['text'])
        if spans is None:
            skipped += 1
            continue
        answer_str = get_answer_str(s['text'])

        # Find target event caption from Q
        q_match = re.search(r"'(.+?)'", s['Q'])
        if not q_match:
            skipped += 1
            continue
        target_event = q_match.group(1)

        segments = metadata[audio_id]['segments']
        total_duration = metadata[audio_id]['total_duration']

        # For multi-span answers, use first span for think target text
        target_start, target_end = spans[0]
        new_text = make_think_text(segments, target_event, target_start, target_end)
        # Replace answer with original (may contain multiple spans)
        new_text = re.sub(r'<answer>.*?</answer>', f'<answer>{answer_str}</answer>', new_text, flags=re.DOTALL)

        new_samples.append({
            "recipe_id": s['recipe_id'],
            "task": s['task'],
            "is_negative": s.get('is_negative', False),
            "path": path,
            "total_duration": total_duration,
            "Q": s['Q'],
            "text": new_text,
        })

    print(f"Converted {len(new_samples)} samples (skipped {skipped})")
    out = {"annotation": new_samples}
    json.dump(out, open(OUTPUT_PATH, "w"), indent=2, ensure_ascii=False)
    print(f"Saved to {OUTPUT_PATH}")

    print("\nSample comparison:")
    orig = samples[0]
    new = new_samples[0]
    print(f"Original: {orig['text'][:150]}")
    print(f"Verbose:  {new['text'][:200]}")


if __name__ == "__main__":
    main()
