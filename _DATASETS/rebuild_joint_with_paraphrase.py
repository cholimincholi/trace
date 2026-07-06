#!/usr/bin/env python3
"""
Step 2/2 of the lexical-surface diversification recipe (timeline-only).

Consumes the paraphrase cache produced by `paraphrase_qwen72b.py` (which maps
SHA1(caption) → {rewrite_1, rewrite_2, rewrite_3}) and emits a new joint
training set in which each timeline event label is independently sampled from
{original, rewrite_1, rewrite_2, rewrite_3}. Options, Q, and the <answer>
block remain at their original AudioCaps form, so the surface-level bijection
between option text and timeline caption is broken while the answer
distribution that downstream parsers expect is preserved.

Per-segment (not per-sample) sampling: each segment in a single sample may
draw from a different rewrite variant, maximising lexical diversity inside
a single timeline.

Usage:
    python rebuild_joint_with_paraphrase.py \\
        --joint   _DATASETS/joint_paper_final_38k_rat_v4.json \\
        --cache   _DATASETS/paraphrase_cache_v4.json \\
        --output  _DATASETS/joint_paper_final_v4_mgalaT_40k.json
"""
import argparse, json, re, hashlib, random
from collections import Counter

TIME_PAT = re.compile(r"(\d+\.\d+)\s*[-–]\s*(\d+\.\d+)\s*s?:\s*([^.<]+?)\.(?=\s|$|<)")

VARIANTS_DEFAULT = ["original", "rewrite_1", "rewrite_2", "rewrite_3"]


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def load_cache(path):
    return json.load(open(path))


def pick_variant(cache, caption, rng, variants, weights):
    """Sample one variant of `caption` from {original, rewrite_1/2/3}.

    Falls back to the original caption if the cache lookup is missing, the
    sampled variant key is absent, or the sampled value is empty/invalid.
    """
    e = cache.get(sha1(caption))
    pick = rng.choices(variants, weights=weights, k=1)[0]
    if pick == "original" or e is None:
        return caption, "original"
    v = e.get(pick)
    if not isinstance(v, str) or not v.strip():
        return caption, "fallback_original"
    return v.strip(), pick


def rewrite_timeline(text: str, cache, rng, variants, weights):
    """For every '<S>-<E>s: <caption>.' inside <think>...</think>, sample
    a variant per segment. Returns (new_text, list_of_picks)."""
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if not m:
        return text, []
    block = m.group(1)
    picks = []

    def _sub(mm):
        s, e, cap = mm.group(1), mm.group(2), mm.group(3).strip()
        new, pick = pick_variant(cache, cap, rng, variants, weights)
        picks.append(pick)
        return f"{s}-{e}s: {new}."

    new_block = TIME_PAT.sub(_sub, block)
    new_text = text.replace(m.group(0), f"<think>{new_block}</think>")
    return new_text, picks


def parse_mix(s):
    keys, weights = [], []
    for part in s.split(","):
        k, w = part.split(":")
        keys.append(k.strip()); weights.append(float(w))
    return keys, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint",  required=True)
    ap.add_argument("--cache",  required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant_mix",
                    default="original:0.1,rewrite_1:0.3,rewrite_2:0.3,rewrite_3:0.3",
                    help="Per-segment sampling distribution over "
                         "{original, rewrite_1, rewrite_2, rewrite_3}. "
                         "Default 10% original, 90% paraphrase (split evenly).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    variants, weights = parse_mix(args.variant_mix)
    # Normalise just in case
    tot = sum(weights); weights = [w / tot for w in weights]
    print(f"variant mix: {dict(zip(variants, [round(w,3) for w in weights]))}")

    cache = load_cache(args.cache)
    n_cached = sum(1 for e in cache.values() if e.get("rewrite_1"))
    print(f"loaded cache: {len(cache)} entries ({n_cached} with valid rewrites)")

    samples = json.load(open(args.joint))["annotation"]
    print(f"loaded joint: {len(samples)} samples")

    pick_stats = Counter()
    task_stats = Counter()
    seg_count = 0
    out_ann = []

    for s in samples:
        s = dict(s)
        task = s.get("task", "")
        if task == "grounding":
            # TAG: untouched (no <think> timeline to rewrite).
            task_stats[("TAG", "unchanged")] += 1
        else:
            new_text, picks = rewrite_timeline(s.get("text", ""), cache, rng,
                                               variants, weights)
            s["text"] = new_text
            for p in picks:
                pick_stats[p] += 1
            seg_count += len(picks)
            task_stats[("TAR", "timeline_rewritten")] += 1
        out_ann.append(s)

    with open(args.output, "w") as f:
        json.dump({"annotation": out_ann}, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {args.output}  | {len(out_ann)} samples")
    print(f"Task stats: {dict(task_stats)}")
    print(f"Total timeline segments rewritten: {seg_count}")
    print(f"Per-segment variant picks:")
    for v in variants:
        c = pick_stats.get(v, 0)
        print(f"  {v:20s}: {c:6d} ({100*c/max(seg_count,1):.1f}%)")
    fb = pick_stats.get("fallback_original", 0)
    if fb:
        print(f"  fallback_original: {fb}  (cache miss or empty rewrite)")


if __name__ == "__main__":
    main()
