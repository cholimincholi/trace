"""Re-annotate Reasoning metadata with new sparse think templates.
Audio files are kept; only query/think/answer regenerated from event_layout.
"""
import json, sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_reasoning_concat import (
    gen_query_ordering, gen_query_nth, gen_query_counting, gen_query_duration,
)


def reannotate(metadata_path: str, out_path: str, seed: int = 42):
    data = json.load(open(metadata_path))
    ann = data.get("annotation", data)

    new_ann = []
    n_fail = 0
    for s in ann:
        subtask = s["subtask"]
        layout_meta = s["event_layout"]
        # Build clips-like list and layout-like tuple list from metadata
        clips = []
        for ev in layout_meta:
            clips.append({
                "caption": ev["caption"],
                "audiocap_id": ev["audiocap_id"],
                "event_class": ev.get("event_class", "single"),
                "is_target": ev.get("is_target", False),
            })
        # layout = list of (start, end, idx_in_clips)
        # The metadata is already sorted by start time; idx maps directly
        layout = [(ev["start"], ev["end"], i) for i, ev in enumerate(layout_meta)]

        # Pick generator
        if subtask == "ordering":
            gen = gen_query_ordering
        elif subtask == "nth":
            gen = gen_query_nth
        elif subtask == "counting":
            gen = gen_query_counting
        elif subtask == "duration":
            gen = gen_query_duration
        else:
            n_fail += 1
            continue

        # Use deterministic seed per-sample for reproducibility
        rng = np.random.RandomState(seed + hash(s["sample_id"]) % (2**31))
        result = gen(clips, layout, rng)
        if result is None:
            n_fail += 1
            continue
        Q, think, answer, ans_spans = result

        new_s = dict(s)
        new_s["query"] = Q
        new_s["think"] = think
        new_s["answer"] = answer
        # answer_spans
        if isinstance(ans_spans, list):
            new_s["answer_spans"] = [[float(a), float(b)] for a, b in ans_spans]
        else:
            new_s["answer_spans"] = [float(ans_spans[0]), float(ans_spans[1])]
        new_ann.append(new_s)

    json.dump({"annotation": new_ann}, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {out_path}  n={len(new_ann)}  failed={n_fail}")

    # Token check
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
        import random
        sample = random.sample(new_ann, min(500, len(new_ann)))
        from collections import defaultdict
        by_st = defaultdict(list)
        for s in sample:
            text = s["think"] + "\n" + s["answer"]
            n_tok = len(tok.encode(text))
            by_st[s["subtask"]].append(n_tok)
        print("\nToken counts (think + answer):")
        for st, tks in by_st.items():
            print(f"  {st:10s}: median={sorted(tks)[len(tks)//2]:>3d}  mean={sum(tks)/len(tks):>3.0f}  max={max(tks):>3d}")
    except Exception as e:
        print(f"Token check skipped: {e}")


if __name__ == "__main__":
    reannotate(sys.argv[1], sys.argv[2])
