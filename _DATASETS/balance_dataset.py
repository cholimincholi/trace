"""Bias-control via stratified subsampling.

Balances:
- Audio length (5 bins in [10, 60]s)
- Answer span start position (5 bins, normalized to [0,1])
- Answer span duration (5 bins, [0, 5, 10, 15, 20, ∞])

Usage:
    python balance_dataset.py --input PATH.json --output OUT.json --n_target 30000 \
        --mode amr   # or reasoning
"""
import argparse, json, random, math
from collections import defaultdict, Counter


def get_answer_spans(sample, mode):
    """Extract answer spans from sample. Returns list of (start, end) or empty."""
    if mode == "amr":
        # AMR format: answer_start, answer_end (single or list for multi)
        s = sample.get("answer_start")
        e = sample.get("answer_end")
        if s is None or e is None:
            return []
        if isinstance(s, list):
            return list(zip(s, e))
        else:
            return [(s, e)]
    elif mode == "reasoning":
        # Reasoning metadata: answer_spans = [start, end] or [[s, e], ...]
        spans = sample.get("answer_spans", [])
        if not spans:
            return []
        if isinstance(spans, list) and len(spans) == 2 and not isinstance(spans[0], list):
            return [tuple(spans)]
        elif isinstance(spans, list) and all(isinstance(x, list) for x in spans):
            return [tuple(x) for x in spans]
        return []
    return []


def bin_value(v, edges):
    """Bin v into edges. Edges = [e0, e1, ..., eN] → bin 0..N-1."""
    for i, e in enumerate(edges):
        if v < e:
            return max(0, i - 1)
    return len(edges) - 2


# Bin edges
AUDIO_LEN_EDGES = [10, 20, 30, 40, 50, 60.01]    # 5 bins
POSITION_EDGES = [0, 0.2, 0.4, 0.6, 0.8, 1.01]   # 5 bins
SPAN_DUR_EDGES = [0, 3, 6, 10, 15, 100]          # 5 bins


def compute_bin_key(sample, mode):
    """Compute (audio_len_bin, position_bin, span_dur_bin) tuple."""
    dur = sample.get("total_duration", 0)
    audio_bin = bin_value(dur, AUDIO_LEN_EDGES)
    spans = get_answer_spans(sample, mode)
    if spans:
        # Use first span's position
        s, e = spans[0]
        norm_pos = s / max(dur, 1e-6)
        pos_bin = bin_value(norm_pos, POSITION_EDGES)
        span_dur = e - s
        span_bin = bin_value(span_dur, SPAN_DUR_EDGES)
    else:
        pos_bin = 0; span_bin = 0
    return (audio_bin, pos_bin, span_bin)


def analyze(samples, mode):
    """Print bin distribution stats."""
    counter = Counter(compute_bin_key(s, mode) for s in samples)
    audio_dist = Counter()
    pos_dist = Counter()
    span_dist = Counter()
    for key, count in counter.items():
        audio_dist[key[0]] += count
        pos_dist[key[1]] += count
        span_dist[key[2]] += count
    print(f"\nTotal: {len(samples)}")
    print(f"Audio length bins (10-20, 20-30, 30-40, 40-50, 50-60):")
    for i in range(5): print(f"  bin {i}: {audio_dist[i]} ({audio_dist[i]/len(samples)*100:.1f}%)")
    print(f"Position bins (norm answer start 0-0.2, 0.2-0.4, ..., 0.8-1.0):")
    for i in range(5): print(f"  bin {i}: {pos_dist[i]} ({pos_dist[i]/len(samples)*100:.1f}%)")
    print(f"Span duration bins (0-3, 3-6, 6-10, 10-15, 15+):")
    for i in range(5): print(f"  bin {i}: {span_dist[i]} ({span_dist[i]/len(samples)*100:.1f}%)")


def balance(samples, mode, n_target, seed=42):
    """Subsample to balance bins. Returns balanced list of n_target samples."""
    rng = random.Random(seed)
    # Group by bin tuple
    by_bin = defaultdict(list)
    for s in samples:
        key = compute_bin_key(s, mode)
        by_bin[key].append(s)

    n_bins = len(by_bin)
    if n_bins == 0:
        return []

    # Target per bin (uniform target). If a bin has fewer, use all.
    quota_per_bin = max(1, n_target // n_bins)

    balanced = []
    underfilled = 0
    for key, items in by_bin.items():
        if len(items) >= quota_per_bin:
            balanced.extend(rng.sample(items, quota_per_bin))
        else:
            balanced.extend(items)
            underfilled += quota_per_bin - len(items)

    # If we didn't fill n_target due to underfilling, top up from largest bins
    if len(balanced) < n_target:
        # Sort bins by remaining capacity
        remaining = []
        for key, items in by_bin.items():
            current = sum(1 for b in balanced if compute_bin_key(b, mode) == key)
            extra = items[current:] if len(items) > current else []
            remaining.extend(extra)
        rng.shuffle(remaining)
        balanced.extend(remaining[:n_target - len(balanced)])

    # Trim to exact n_target
    if len(balanced) > n_target:
        balanced = balanced[:n_target]

    return balanced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metadata JSON")
    parser.add_argument("--output", required=True, help="Output path for balanced JSON")
    parser.add_argument("--n_target", type=int, default=30000)
    parser.add_argument("--mode", choices=["amr", "reasoning"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()

    data = json.load(open(args.input))
    ann = data.get("annotation", data) if isinstance(data, dict) else data
    print(f"Loaded {len(ann)} samples from {args.input}")

    print(f"\n=== BEFORE balancing ===")
    analyze(ann, args.mode)

    if args.analyze_only:
        return

    balanced = balance(ann, args.mode, args.n_target, seed=args.seed)
    print(f"\n=== AFTER balancing (n={len(balanced)}) ===")
    analyze(balanced, args.mode)

    out = {"annotation": balanced}
    json.dump(out, open(args.output, "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
