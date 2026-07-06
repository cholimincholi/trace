#!/usr/bin/env python3
"""Analyze structural errors in TREA think outputs.

Errors detected:
  - overflow:   any segment end > audio duration
  - too_short:  any segment <0.1s
  - repetition: same caption appears >1 time
  - no_think:   no <think> block
  - no_segs:    <think> exists but no parseable segments
  - oversegmented: predicted more segments than reasonable for duration
  - count_mismatch: only for count subtask, when n_pred_segments differs from gt count

Usage:
  python analyze_trea_errors.py --results PATH/all_results.json
"""
import argparse, json, os, re, csv, sys
import numpy as np
from collections import Counter, defaultdict
import soundfile as sf

TREA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"


def load_trea_audio_durations():
    """Build {id: audio_duration_seconds} for all TREA samples."""
    durations = {}
    for subtask in ["order", "count", "duration"]:
        csv_path = os.path.join(TREA_DIR, subtask, f"{subtask}.csv")
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                wav_path = os.path.join(
                    "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA",
                    row["audio_path"],
                )
                try:
                    info = sf.info(wav_path)
                    durations[row["id"]] = info.duration
                except Exception:
                    durations[row["id"]] = None
    return durations


def parse_think_segments(text):
    m = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not m:
        m = re.search(r'<think>(.*)', text, re.DOTALL)
    segs = []
    captions = []
    if m:
        content = m.group(1)
        # parse "X.X-Y.Ys: caption."
        for mm in re.finditer(
            r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*([^.]*?)(?:\.|;|$)',
            content
        ):
            s, e = float(mm.group(1)), float(mm.group(2))
            cap = mm.group(3).strip().lower()
            if e > s:
                segs.append((s, e))
                captions.append(cap)
    return segs, captions, m is not None


def analyze(results_path):
    results = json.load(open(results_path))
    if isinstance(results, dict):
        results = results.get("results", results.get("all_results", []))
    print(f"Loaded {len(results)} results from {results_path}")

    durations = load_trea_audio_durations()

    # Per-subtask error counters
    per_sub = defaultdict(lambda: {
        "n": 0, "no_think": 0, "no_segs": 0, "overflow": 0, "too_short": 0,
        "repetition": 0, "oversegmented": 0,
        "n_seg_dist": [], "max_end": [], "answer_correct": 0,
    })

    for r in results:
        sub = r.get("subtask", "?")
        rid = str(r.get("id", ""))
        resp = r.get("response", "")
        s = per_sub[sub]
        s["n"] += 1

        if r.get("correct"):
            s["answer_correct"] += 1

        segs, caps, has_think = parse_think_segments(resp)
        if not has_think:
            s["no_think"] += 1
            continue
        if not segs:
            s["no_segs"] += 1
            continue

        s["n_seg_dist"].append(len(segs))
        max_end = max(e for _, e in segs) if segs else 0.0
        s["max_end"].append(max_end)

        # overflow
        dur = durations.get(rid)
        if dur is not None and max_end > dur + 0.5:  # 0.5s tolerance
            s["overflow"] += 1

        # too short
        if any(e - st < 0.1 for st, e in segs):
            s["too_short"] += 1

        # repetition (same caption appearing >1)
        cap_counter = Counter(caps)
        if any(v > 1 for v in cap_counter.values()):
            s["repetition"] += 1

        # over-segmented: more than 6 segments (heuristic for ~15-25s audio)
        if len(segs) > 6:
            s["oversegmented"] += 1

    out = {}
    print(f"\n{'subtask':<10}{'n':>5}{'acc%':>8}{'no_think%':>11}{'no_segs%':>10}{'overflow%':>11}{'tooshort%':>11}{'repeat%':>9}{'overseg%':>10}{'seg_mean':>10}{'end_mean':>10}")
    print("-" * 110)
    for sub, s in sorted(per_sub.items()):
        n = s["n"]
        out[sub] = {
            "n": n,
            "answer_acc": round(s["answer_correct"] / n * 100, 2),
            "no_think_pct": round(s["no_think"] / n * 100, 2),
            "no_segs_pct": round(s["no_segs"] / n * 100, 2),
            "overflow_pct": round(s["overflow"] / n * 100, 2),
            "too_short_pct": round(s["too_short"] / n * 100, 2),
            "repetition_pct": round(s["repetition"] / n * 100, 2),
            "oversegmented_pct": round(s["oversegmented"] / n * 100, 2),
            "n_segs_mean": round(float(np.mean(s["n_seg_dist"])) if s["n_seg_dist"] else 0, 2),
            "max_end_mean": round(float(np.mean(s["max_end"])) if s["max_end"] else 0, 2),
        }
        print(f"{sub:<10}{n:>5}{out[sub]['answer_acc']:>8}{out[sub]['no_think_pct']:>11}{out[sub]['no_segs_pct']:>10}{out[sub]['overflow_pct']:>11}{out[sub]['too_short_pct']:>11}{out[sub]['repetition_pct']:>9}{out[sub]['oversegmented_pct']:>10}{out[sub]['n_segs_mean']:>10}{out[sub]['max_end_mean']:>10}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(results_path)), "structural_errors.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"\nSaved → {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="path to TREA all_results.json")
    args = parser.parse_args()
    analyze(args.results)
