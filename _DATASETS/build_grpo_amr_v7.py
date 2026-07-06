#!/usr/bin/env python3
"""
Build GRPO training JSON for v7 multi-reward GRPO.

Takes v5 metadata (medium+hard, single+long subset), samples N items randomly,
formats into AMR-compatible JSON. The `text` field embeds a <think> block with
the chronological timeline (target + distractor segments) so the existing
dataset_grpo._parse_timeline_segments can extract all_segments for the
timeline_reward without any code modification.

Output schema (per item):
{
    "recipe_id": str,
    "task": "grounding",
    "is_negative": false,
    "path": "/abs/path/to/audio.wav",
    "total_duration": float,
    "Q": "Find the moment when '...' occurs.",
    "text": "<think>\n<segments...>\n</think>\n<answer>X to Y</answer>",
}

Usage:
    python build_grpo_amr_v7.py --output _DATASETS/AudioCapsConcat_v5/grpo_v7_5k.json
"""
import argparse, json, os, random
from collections import Counter


def build_think_block(sample):
    """Construct <think>...</think> with chronological timeline of all events.

    Uses event_layout (or reconstructs from target_spans + distractor_spans) to
    place segments in chronological order. Each line: "X.X-Y.Ys: caption."
    Format matches the v7 cold-start SFT training format.
    """
    target_cap = sample["query"]
    d_info = sample.get("distractor_info", [])
    d_caps = [d.get("caption", "(unknown sound)") for d in d_info]

    layout = sample.get("event_layout", [])
    if layout:
        # Use saved chronological order
        ordered = []
        for ev in sorted(layout, key=lambda e: e["start"]):
            s, e = ev["start"], ev["end"]
            if ev["tag"] == "t":
                cap = target_cap
            else:
                idx = ev["idx"]
                cap = d_caps[idx] if idx < len(d_caps) else "(unknown sound)"
            ordered.append((s, e, cap))
    else:
        # Fallback: rebuild from spans
        events = []
        for s, e in sample.get("target_spans", []):
            events.append((s, e, target_cap))
        for i, (s, e) in enumerate(sample.get("distractor_spans", [])):
            cap = d_caps[i] if i < len(d_caps) else "(unknown sound)"
            events.append((s, e, cap))
        events.sort(key=lambda x: x[0])
        ordered = events

    lines = [f"{s:.1f}-{e:.1f}s: {cap}." for s, e, cap in ordered]
    return "<think>\n" + "\n".join(lines) + "\n</think>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta_file", default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v5/metadata/grpo_pool_10k.json",
                   help="Source metadata pool (already filtered to medium+hard, single+long, no cold-start leak)")
    p.add_argument("--num", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--audio_root", default="/home1/irteam/Qwen2Audio-GRPO")
    p.add_argument("--difficulty_filter", default=None,
                   help="If set, restrict to this difficulty level (e.g. 'medium', 'hard')")
    args = p.parse_args()

    with open(args.meta_file) as f:
        pool = json.load(f)
    pool = [s for s in pool if s.get("success", True)]
    if args.difficulty_filter:
        pool = [s for s in pool if s["difficulty"]["level"] == args.difficulty_filter]
        print(f"After difficulty filter ({args.difficulty_filter}): {len(pool)}")
    print(f"Loaded pool: {len(pool)} samples")
    print(f"  difficulty: {dict(Counter(s['difficulty']['level'] for s in pool))}")
    print(f"  mode:       {dict(Counter(s.get('mode','?') for s in pool))}")

    random.seed(args.seed)
    random.shuffle(pool)
    selected = pool[:args.num]

    out = []
    for s in selected:
        ans_s, ans_e = s["answer_start"], s["answer_end"]
        if isinstance(ans_s, list):
            ans_s, ans_e = ans_s[0], ans_e[0]

        audio_path = s.get("audio_path", "")
        if not audio_path.startswith("/"):
            audio_path = os.path.join(args.audio_root, audio_path)

        think = build_think_block(s)
        text = f"{think}\n<answer>{round(ans_s, 3)} to {round(ans_e, 3)}</answer>"

        item = {
            "recipe_id":      s["sample_id"],
            "task":           "grounding",
            "is_negative":    False,
            "path":           audio_path,
            "total_duration": float(s["total_duration"]),
            "Q":              f"Find the moment when '{s['query']}' occurs.",
            "text":           text,
        }
        out.append(item)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"annotation": out}, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(out)} samples → {args.output}")
    print(f"  difficulty: {dict(Counter(s['difficulty']['level'] for s in selected))}")
    print(f"  mode:       {dict(Counter(s.get('mode','?') for s in selected))}")
    print(f"\nSample item:")
    import pprint
    pprint.pprint({k: (v[:120]+'...' if isinstance(v,str) and len(v)>120 else v) for k,v in out[0].items()})


if __name__ == "__main__":
    main()
