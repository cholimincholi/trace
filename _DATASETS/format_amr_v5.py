#!/usr/bin/env python3
"""Format AudioCapsConcat_v5 metadata -> AMR grounding SFT json (no-think).

Matches the schema of amr_only_paper_28k.json:
  {recipe_id, task=grounding, is_negative, path, total_duration, Q, text, mode, subtask=amr}
  - single-window  -> Q "Find the moment when 'X' occurs."   text <answer>s to e</answer>
  - multi-window   -> Q "Find ALL moments when 'X' occurs."   text <answer>s1 to e1, s2 to e2</answer>

Usage:
  python format_amr_v5.py \
    --metadata AudioCapsConcat_v5/metadata/train_metadata.json \
    --output   AudioCapsConcat_v5/amr_v5_30k.json
"""
import argparse, json, os


def make_record(s, audio_root):
    spans = sorted([list(map(float, sp)) for sp in s["target_spans"]], key=lambda x: x[0])
    multi = len(spans) > 1
    body = ", ".join(f"{a:.3f} to {b:.3f}" for a, b in spans)
    query = s["query"]
    Q = (f"Find ALL moments when '{query}' occurs." if multi
         else f"Find the moment when '{query}' occurs.")
    path = s["audio_path"]
    if not os.path.isabs(path):
        path = os.path.abspath(os.path.join(audio_root, path))
    return {
        "recipe_id": s["sample_id"],
        "task": "grounding",
        "is_negative": False,
        "path": path,
        "total_duration": s["total_duration"],
        "Q": Q,
        "text": f"<answer>{body}</answer>",
        "mode": s.get("mode", "single"),
        "subtask": "amr",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audio_root", default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS",
                    help="Base dir to resolve relative audio_path (build ran from _DATASETS).")
    args = ap.parse_args()

    meta = json.load(open(args.metadata))
    recs = [make_record(s, args.audio_root) for s in meta if s.get("success", True) and s.get("target_spans")]

    out = {"annotation": recs}
    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    n_multi = sum(1 for r in recs if r["text"].count(" to ") > 1)
    print(f"Wrote {len(recs)} grounding records -> {args.output}")
    print(f"  single-window: {len(recs)-n_multi}  multi-window: {n_multi}")


if __name__ == "__main__":
    main()
