#!/usr/bin/env python3
"""Think-answer consistency analyzer.

Joins eval results with val annotation by recipe_id to get Q, then checks
subtask-specific consistency between <think> and <answer>:

  counting_instance: # of think segments matching the target caption ≠ answer number
  counting_distinct: # unique captions in think ≠ answer number
  position (Nth):    Nth segment caption ≠ answer
  duration:          answer caption's think-segment is NOT longest/shortest as asked
  ordering:          (skip; semantic match too noisy)
"""
import argparse, json, os, re
from collections import defaultdict
from difflib import SequenceMatcher


VAL_ANN_PATH = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json"


def parse_think(text):
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if not m:
        m = re.search(r"<think>(.*)", text, re.DOTALL)
    if not m:
        return []
    body = m.group(1)
    out = []
    for mm in re.finditer(
        r"(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*([^.]*?)(?:\.|;|\n|$)",
        body
    ):
        s, e = float(mm.group(1)), float(mm.group(2))
        cap = mm.group(3).strip()
        if e > s and cap:
            out.append((s, e, cap))
    return out


def parse_answer(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".,!?;:'\"")


def fuzzy_eq(a, b, t=0.7):
    a, b = norm(a), norm(b)
    if not a or not b:
        return False
    if a == b:
        return True
    return SequenceMatcher(None, a, b).ratio() >= t


def parse_int(s):
    m = re.search(r"-?\d+", str(s))
    return int(m.group()) if m else None


def get_quoted(q):
    for pat in [r"'([^']+)'", r'"([^"]+)"']:
        m = re.search(pat, q)
        if m:
            return m.group(1)
    return None


def get_position_n(q):
    table = {"FIRST": 1, "SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5,
             "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
    for word, n in table.items():
        if re.search(rf"\b{word}\b", q, re.IGNORECASE):
            return n
    return None


def is_shortest(q):
    return bool(re.search(r"\b(shortest|short)\b", q, re.IGNORECASE))


def is_longest(q):
    return bool(re.search(r"\b(longest|long|greatest)\b", q, re.IGNORECASE))


def analyze(results_path, val_path=VAL_ANN_PATH):
    results = json.load(open(results_path))
    if isinstance(results, dict):
        results = results.get("results", results.get("all_results", results))
    val = json.load(open(val_path))
    val_ann = val.get("annotation", val) if isinstance(val, dict) else val
    q_by_id = {s.get("recipe_id"): s.get("Q", "") for s in val_ann}
    print(f"Loaded {len(results)} results, {len(q_by_id)} val Q entries")

    stats = defaultdict(lambda: {
        "n": 0,
        "answer_correct": 0,
        # mismatch counts (only when applicable)
        "mismatch_count": 0,         # for counting_*
        "mismatch_position": 0,      # for position
        "mismatch_duration": 0,      # for duration
        "n_applicable": 0,           # samples where check applies
    })

    for r in results:
        sub = r.get("subtask", "?")
        resp = r.get("response", "")
        gt_ans = r.get("gt_answer", "")
        pred_ans = r.get("pred_answer") or parse_answer(resp)
        Q = q_by_id.get(r.get("recipe_id", ""), "")
        segs = parse_think(resp)
        captions = [c for _, _, c in segs]

        s = stats[sub]
        s["n"] += 1
        if norm(pred_ans) == norm(gt_ans):
            s["answer_correct"] += 1

        if not segs:
            continue

        if sub == "counting_instance":
            target = get_quoted(Q)
            ans_n = parse_int(pred_ans)
            if target is None or ans_n is None:
                continue
            # Count think segments whose caption fuzzy-matches target
            match_n = sum(1 for c in captions if fuzzy_eq(c, target, t=0.6))
            s["n_applicable"] += 1
            if match_n != ans_n:
                s["mismatch_count"] += 1

        elif sub == "counting_distinct":
            ans_n = parse_int(pred_ans)
            if ans_n is None:
                continue
            # Count distinct captions (case-insensitive, normalized)
            uniq = set(norm(c) for c in captions)
            s["n_applicable"] += 1
            if len(uniq) != ans_n:
                s["mismatch_count"] += 1

        elif sub == "position":
            n = get_position_n(Q)
            if n is None or n > len(segs):
                continue
            s["n_applicable"] += 1
            nth_cap = captions[n - 1]
            if not fuzzy_eq(nth_cap, pred_ans, t=0.6):
                s["mismatch_position"] += 1

        elif sub == "duration":
            if not (is_shortest(Q) or is_longest(Q)):
                continue
            shortest = is_shortest(Q)
            # Find think segment matching answer
            durs = [(e - st, c) for st, e, c in segs]
            ans_dur = None
            for d, c in durs:
                if fuzzy_eq(c, pred_ans, t=0.6):
                    ans_dur = d
                    break
            if ans_dur is None:
                continue
            extremum = min(d for d, _ in durs) if shortest else max(d for d, _ in durs)
            s["n_applicable"] += 1
            if abs(ans_dur - extremum) > 0.5:  # not the extremum
                s["mismatch_duration"] += 1

    # Print
    print(f"\n{'subtask':<22}{'n':>5}{'acc%':>7}{'mismatch_count%':>17}{'pos_miss%':>11}{'dur_miss%':>11}{'(applicable)':>14}")
    print("-" * 90)
    for sub, s in sorted(stats.items()):
        n = s["n"]
        app = s["n_applicable"]
        pct = lambda k: (s[k] / app * 100) if app else 0.0
        acc = s["answer_correct"] / n * 100
        cm = pct("mismatch_count") if "counting" in sub else "-"
        pm = pct("mismatch_position") if sub == "position" else "-"
        dm = pct("mismatch_duration") if sub == "duration" else "-"
        cm_s = f"{cm:.1f}" if isinstance(cm, float) else cm
        pm_s = f"{pm:.1f}" if isinstance(pm, float) else pm
        dm_s = f"{dm:.1f}" if isinstance(dm, float) else dm
        print(f"{sub:<22}{n:>5}{acc:>7.1f}{cm_s:>17}{pm_s:>11}{dm_s:>11}{app:>14}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(results_path)), "consistency_errors.json")
    json.dump({sub: {k: v for k, v in s.items()} for sub, s in stats.items()},
              open(out_path, "w"), indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    args = p.parse_args()
    analyze(args.results)
