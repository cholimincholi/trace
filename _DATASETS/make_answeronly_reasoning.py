#!/usr/bin/env python3
"""Transform reasoning SFT think-timeline to ANSWER-SEGMENT-ONLY.

Difference vs source: the <think> keeps only the timeline segment that
corresponds to the correct answer (for ordering/position/duration), instead of
the full multi-segment timeline. Counting subtasks keep the full timeline
(count is defined over all events — no single answer segment). <answer> unchanged.

Usage:
  python make_answeronly_reasoning.py \
    --src Reasoning_v1/sft_mcq_v2_train_think_15k.json \
    --out Reasoning_v1/sft_mcq_v2_train_think_answeronly_15k.json
"""
import argparse, json, re
from collections import Counter

SEG_RE = re.compile(r'\d+\.?\d*\s*-\s*\d+\.?\d*\s*s\s*:')


def split_segments(body):
    """Split a think body into segment strings, each starting with 'X-Ys:'."""
    starts = [m.start() for m in SEG_RE.finditer(body)]
    if not starts:
        return []
    starts.append(len(body))
    return [body[starts[i]:starts[i + 1]].strip() for i in range(len(starts) - 1)]


def norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def seg_desc(seg):
    return SEG_RE.sub('', seg, count=1).strip()


def jaccard(a, b):
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def transform(rec):
    text = rec["text"]
    m = re.search(r'<think>(.*?)</think>(.*)$', text, re.DOTALL)
    if not m:
        return rec, "no_think"
    body, after = m.group(1).strip(), m.group(2)
    subtask = rec.get("subtask", "")
    task = rec.get("task", "")

    # counting needs the full timeline → keep as-is
    if "counting" in subtask or "counting" in task:
        return rec, "counting_full"

    segs = split_segments(body)
    if not segs:
        return rec, "no_segs"

    correct = rec.get("correct", "") or ""
    cn = norm(correct)
    best = None
    # 1) exact normalized substring match
    for seg in segs:
        if cn and cn in norm(seg_desc(seg)):
            best = seg
            break
    # 2) fallback: highest token-Jaccard with correct
    if best is None and correct:
        best = max(segs, key=lambda s: jaccard(seg_desc(s), correct))
        if jaccard(seg_desc(best), correct) < 0.3:
            return rec, "no_match"

    new_text = f"<think>\n{best}\n</think>{after}"
    rec2 = dict(rec)
    rec2["text"] = new_text
    return rec2, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.load(open(args.src))
    ann = d.get("annotation", d) if isinstance(d, dict) else d
    out, stats = [], Counter()
    by_sub = Counter()
    for rec in ann:
        r2, status = transform(rec)
        stats[status] += 1
        if status in ("ok", "counting_full"):
            out.append(r2)
        by_sub[(rec.get("subtask", "?"), status)] += 1

    json.dump({"annotation": out}, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"transform status: {dict(stats)}")
    print(f"kept {len(out)}/{len(ann)} → {args.out}")
    print("by subtask×status:")
    for k, v in sorted(by_sub.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
