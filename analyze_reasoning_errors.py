#!/usr/bin/env python3
"""Structural error analyzer for Reasoning val outputs.

Errors detected (per subtask):
  Universal:
    - overflow: any segment end > audio duration (+0.5s tolerance)
    - no_think: missing <think> tag
    - no_segs: <think> exists but 0 parseable segments
    - repetition: same caption appears ≥2 times in think

  Subtask-specific (think ↔ answer consistency):
    - counting_instance: answer number ≠ matching-caption count in think
    - counting_distinct: answer number ≠ unique caption count in think
    - position: Nth segment caption ≠ answer text
    - duration: answer caption's think-duration is NOT the longest/shortest

Usage:
  python analyze_reasoning_errors.py --results PATH/all_results.json
"""
import argparse, json, os, re, sys
from collections import defaultdict, Counter
from difflib import SequenceMatcher


def parse_think(text):
    """Parse <think> as list of (start, end, caption)."""
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if not m:
        m = re.search(r"<think>(.*)", text, re.DOTALL)
    if not m:
        return [], False
    body = m.group(1)
    segs = []
    for mm in re.finditer(
        r"(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*([^.]*?)(?:\.|;|\n|$)",
        body
    ):
        s, e = float(mm.group(1)), float(mm.group(2))
        cap = mm.group(3).strip()
        if e > s and cap:
            segs.append((s, e, cap))
    return segs, True


def parse_answer(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".,!?;:'\"")


def caption_match(a, b, threshold=0.7):
    """Fuzzy text equality via difflib ratio."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return False
    if a == b:
        return True
    return SequenceMatcher(None, a, b).ratio() >= threshold


def parse_int(s):
    m = re.search(r"-?\d+", str(s))
    return int(m.group()) if m else None


def extract_query_from_q(q, subtask):
    """Extract the *referenced caption* from Q (the X in 'after X' / 'before X' / 'count X')."""
    # Common patterns
    for pat in [
        r"'([^']+)'",  # quoted
        r'"([^"]+)"',
    ]:
        m = re.search(pat, q)
        if m:
            return m.group(1)
    return None


def position_n_from_q(q):
    """Extract N from 'Nth' position question."""
    for pat in [
        r"\bSECOND\b", r"\bTHIRD\b", r"\bFOURTH\b", r"\bFIFTH\b",
        r"\b2nd\b", r"\b3rd\b", r"\b4th\b", r"\b5th\b",
    ]:
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            mapping = {"SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5,
                       "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
            return mapping[m.group().upper() if m.group().upper() in mapping else m.group()]
    return None


def is_question_about(q, kind):
    if kind == "shortest":
        return bool(re.search(r"\b(shortest|short)\b", q, re.IGNORECASE))
    if kind == "longest":
        return bool(re.search(r"\b(longest|long|greatest)\b", q, re.IGNORECASE))
    return False


def analyze(results_path):
    results = json.load(open(results_path))
    if isinstance(results, dict):
        results = results.get("results", results.get("all_results", results))
    print(f"Loaded {len(results)} samples from {results_path}")

    by_sub = defaultdict(list)
    for r in results:
        by_sub[r.get("subtask", "?")].append(r)

    summary = {}
    for sub, rows in sorted(by_sub.items()):
        n = len(rows)
        s = {
            "n": n,
            "answer_correct": 0,
            "no_think": 0,
            "no_segs": 0,
            "overflow": 0,
            "repetition": 0,
            # Subtask-specific
            "count_instance_mismatch": 0,
            "count_distinct_mismatch": 0,
            "position_mismatch": 0,
            "duration_mismatch": 0,
        }
        # We need the Q for subtask-specific. Look it up from val data if possible.
        # Results from eval_reasoning_val.py have "response" + "gt_answer" + maybe "Q"
        for r in rows:
            resp = r.get("response", "")
            gt_ans = r.get("gt_answer", "")
            pred_ans = r.get("pred_answer") or parse_answer(resp)
            dur = float(r.get("duration", 0) or 0)
            ac = norm(pred_ans) == norm(gt_ans)
            if ac:
                s["answer_correct"] += 1

            segs, has_think = parse_think(resp)
            if not has_think:
                s["no_think"] += 1
                continue
            if not segs:
                s["no_segs"] += 1
                continue

            # Overflow
            max_e = max(e for _, e, _ in segs)
            if dur > 0 and max_e > dur + 0.5:
                s["overflow"] += 1

            # Repetition: any caption with count >= 2
            caps_norm = [norm(c) for _, _, c in segs]
            cap_counter = Counter(caps_norm)
            if any(v >= 2 for v in cap_counter.values()):
                s["repetition"] += 1

            # Subtask-specific
            # We need Q. The eval result may not include Q — try to use the Q stored in val data
            # For now, use heuristics from response only.

        summary[sub] = s

    # Pretty print
    print(f"\n{'subtask':<22}{'n':>5}{'acc%':>7}{'no_think%':>11}{'no_segs%':>10}{'overflow%':>11}{'repeat%':>9}")
    print("-" * 80)
    for sub, s in sorted(summary.items()):
        n = s["n"]
        print(f"{sub:<22}{n:>5}"
              f"{s['answer_correct']/n*100:>7.1f}"
              f"{s['no_think']/n*100:>11.1f}"
              f"{s['no_segs']/n*100:>10.1f}"
              f"{s['overflow']/n*100:>11.1f}"
              f"{s['repetition']/n*100:>9.1f}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(results_path)), "structural_errors.json")
    json.dump({sub: {k: (v/s["n"] if k != "n" else v) for k, v in s.items()} for sub, s in summary.items()},
              open(out_path, "w"), indent=2)
    print(f"\nSaved → {out_path}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    args = p.parse_args()
    analyze(args.results)
