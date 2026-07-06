#!/usr/bin/env python3
"""
Build SFT training data from AudioCapsConcat_v5 metadata + timeline_thinks.json.

Output format (matches existing SFT JSONs like sft_v4_30k.json):
{
  "annotation": [
    {
      "recipe_id": "concat_000001",
      "task": "grounding",
      "is_negative": false,
      "path": "/abs/path/to/audio.wav",
      "total_duration": 53.22,
      "Q": "Find the moment when 'A reversing beep ...' occurs.",
      "text": "<think>\n0-10s: ...\n...\n</think>\n<answer>0.0 to 4.546</answer>",
      "mode": "single",
      "difficulty": {"level": "medium", "confusability": 0.531, ...}
    },
    ...
  ]
}

Usage:
    python build_sft_timeline_v5.py \\
        --meta_file _DATASETS/AudioCapsConcat_v5/metadata/train_metadata.json \\
        --thinks_file _DATASETS/AudioCapsConcat_v5/timeline_thinks.json \\
        --output _DATASETS/AudioCapsConcat_v5/sft_v6_timeline.json \\
        --difficulty medium,hard
"""
import argparse, json, os, re

THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


def fmt_answer(s, e):
    """Format answer span(s) as <answer>...</answer>."""
    if isinstance(s, list):
        # Multi-span (repeat mode): join with semicolons (no precedent — use first occurrence)
        # For SFT, conventionally only the first span is the answer
        s_val, e_val = s[0], e[0]
    else:
        s_val, e_val = s, e
    return f"<answer>{round(s_val, 3)} to {round(e_val, 3)}</answer>"


def build_q(query):
    return f"Find the moment when '{query}' occurs."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta_file", required=True)
    parser.add_argument("--thinks_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio_root", default="/home1/irteam/Qwen2Audio-GRPO",
                        help="Prefix for audio_path (relative paths in metadata are made absolute against this).")
    parser.add_argument("--difficulty", default="medium,hard",
                        help="Comma-separated difficulty levels to include. 'all' = no filter.")
    parser.add_argument("--require_valid", action="store_true",
                        help="Only include samples whose think passed validation in the annotation step.")
    args = parser.parse_args()

    with open(args.meta_file) as f:
        meta = {s["sample_id"]: s for s in json.load(f) if s.get("success", True)}
    print(f"Metadata samples: {len(meta)}")

    with open(args.thinks_file) as f:
        thinks = json.load(f)
    print(f"Think entries: {len(thinks)}")

    levels = set(args.difficulty.split(",")) if args.difficulty != "all" else None

    out = []
    skipped = {"no_think": 0, "diff_filter": 0, "invalid_think": 0, "missing_answer": 0, "missing_audio": 0}

    for sid, sample in meta.items():
        sid_str = str(sid)
        if sid_str not in thinks:
            skipped["no_think"] += 1
            continue

        t = thinks[sid_str]
        level = sample.get("difficulty", {}).get("level")
        if levels is not None and level not in levels:
            skipped["diff_filter"] += 1
            continue

        if args.require_valid and not t.get("valid", False):
            skipped["invalid_think"] += 1
            continue

        # Extract just the <think>...</think> body from raw 72B output
        think_raw = t["think"]
        m = THINK_RE.search(think_raw)
        if not m:
            skipped["invalid_think"] += 1
            continue
        think_body = m.group(1).strip()

        s, e = sample["answer_start"], sample["answer_end"]
        if s is None or e is None:
            skipped["missing_answer"] += 1
            continue

        audio_path = sample.get("audio_path", "")
        if not audio_path.startswith("/"):
            audio_path = os.path.join(args.audio_root, audio_path)

        out.append({
            "recipe_id":      sid_str,
            "task":           "grounding",
            "is_negative":    False,
            "path":           audio_path,
            "total_duration": sample["total_duration"],
            "Q":              build_q(sample["query"]),
            "text":           f"<think>\n{think_body}\n</think>\n{fmt_answer(s, e)}",
            "mode":           sample.get("mode", "single"),
            "difficulty":     sample.get("difficulty", {}),
        })

    print(f"\nFinal SFT samples: {len(out)}")
    print(f"Skipped: {skipped}")
    # Difficulty distribution of output
    from collections import Counter
    diff_dist = Counter(s["difficulty"].get("level", "?") for s in out)
    print(f"Difficulty distribution: {dict(diff_dist)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"annotation": out}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {args.output}")

    # Sample preview
    if out:
        print(f"\n=== Sample preview ===")
        s = out[0]
        print(f"recipe_id: {s['recipe_id']}")
        print(f"Q: {s['Q']}")
        print(f"text:\n{s['text']}")


if __name__ == "__main__":
    main()
