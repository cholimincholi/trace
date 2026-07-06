#!/usr/bin/env python3
"""
Generate SFT annotation JSON for AMR (Audio Moment Retrieval) training.

Naive mode  : <answer>start to end</answer>          (no think)
Hard mode   : <think>...</think><answer>...</answer>  (requires sample_thinks.json)

Usage:
    # Naive SFT (30k, no think)
    python generate_amr_sft.py --mode naive \
        --metadata AudioCapsConcat_Naive/metadata/train_metadata.json \
        --audio_dir AudioCapsConcat_Naive/audio/train \
        --output AudioCapsConcat_Naive/sft_naive_amr_30k.json

    # Hard SFT (30k, with think)
    python generate_amr_sft.py --mode hard \
        --metadata AudioCapsConcat_v3/metadata/train_metadata.json \
        --audio_dir AudioCapsConcat_v3/audio/train \
        --thinks AudioCapsConcat_v3/sample_thinks.json \
        --output AudioCapsConcat_v3/sft_hard_amr_30k.json
"""
import argparse, json, os, random

Q_TEMPLATES_NAIVE = [
    "At what time does '{query}' occur in the audio?",
    "When does '{query}' happen? Provide the start and end time in seconds.",
    "Find the moment when '{query}' occurs. What are the start and end times?",
    "At what point in the audio can '{query}' be heard?",
    "Identify when '{query}' takes place in this audio clip.",
]

FORMAT_INSTRUCTION = (
    " First, describe the acoustic characteristics of the target sound in <think></think> tags. "
    "Then provide the answer in <answer>start to end</answer> format."
)

Q_TEMPLATES_THINK = [t.rstrip("?") + "?" + FORMAT_INSTRUCTION for t in Q_TEMPLATES_NAIVE]


def make_response(sample, thinks, mode):
    start = round(sample["answer_start"], 2)
    end   = round(sample["answer_end"], 2)
    answer = f"<answer>{start} to {end}</answer>"

    if mode == "naive":
        return answer

    # Hard mode: prepend think (keyed by sample_id)
    sid = str(sample["sample_id"])
    if thinks and sid in thinks:
        think_text = thinks[sid]["think"].strip()
        return f"<think>{think_text}</think>\n{answer}"
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",     choices=["naive", "hard"], required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--thinks",   default=None, help="caption_thinks.json (hard mode only)")
    parser.add_argument("--output",   required=True)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    print(f"Loading metadata: {args.metadata}")
    samples = json.load(open(args.metadata))
    print(f"  {len(samples)} samples")

    thinks = None
    if args.mode == "hard":
        if not args.thinks:
            raise ValueError("--thinks required for hard mode")
        thinks = json.load(open(args.thinks))
        print(f"  {len(thinks)} thinks loaded")

    annotation = []
    skipped = 0

    for s in samples:
        sample_id = s["sample_id"]
        level = s["difficulty"]["level"] if isinstance(s["difficulty"], dict) else s["difficulty"]
        # try difficulty subdir first, then flat train dir
        audio_path = os.path.abspath(os.path.join(args.audio_dir, level, f"{sample_id}.wav"))
        if not os.path.exists(audio_path):
            audio_path = os.path.abspath(os.path.join(args.audio_dir, f"{sample_id}.wav"))

        if not os.path.exists(audio_path):
            skipped += 1
            continue

        templates = Q_TEMPLATES_THINK if args.mode == "hard" else Q_TEMPLATES_NAIVE
        q_tmpl = rng.choice(templates)
        question = q_tmpl.format(query=s["query"])
        response = make_response(s, thinks, args.mode)

        annotation.append({
            "recipe_id":      f"amr_{args.mode}_{sample_id}",
            "task":           "grounding",
            "is_negative":    False,
            "path":           audio_path,
            "total_duration": s["total_duration"],
            "Q":              question,
            "text":           response,
            "difficulty":     s["difficulty"],
        })

    rng.shuffle(annotation)
    print(f"Generated {len(annotation)} samples (skipped {skipped} missing audio)")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"annotation": annotation}, f, ensure_ascii=False)
    print(f"Saved → {args.output}")

    # Preview
    s = annotation[0]
    print(f"\nSample preview:")
    print(f"  Q:    {s['Q']}")
    print(f"  text: {s['text'][:120]}")


if __name__ == "__main__":
    main()
