#!/usr/bin/env python3
"""Re-score a tsqa_results.json with a NEAREST-OPTION parser fallback.

When the model's <answer> is a numeric/timestamp value that doesn't exactly
match any option (e.g. answer '2.59s' vs options ['3.1s','4.2s','2.5s','1.9s']),
exact-token matching fails -> no_match. This rescorer, when ALL options are
numeric-parseable, parses the model's numeric answer and picks the nearest
option. Falls back to the original pred_idx otherwise (no change for text MCQ).

Usage: python rescore_tsqa_nearest.py Eval/count3_tsqa/grpo/tsqa_results.json
"""
import json, re, sys
from collections import defaultdict

NUM = re.compile(r'-?\d+\.?\d*')

def first_num(s):
    m = NUM.search(str(s))
    return float(m.group()) if m else None

def answer_num(resp):
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", resp, re.S)
    cand = m.group(1) if m else resp
    return first_num(cand)

def rescore(path):
    r = json.load(open(path))
    by = defaultdict(lambda: [0, 0])          # original
    by_n = defaultdict(lambda: [0, 0])        # nearest
    changed = 0
    for x in r:
        qt = x["question_type"]
        choices = x.get("choices", [])
        gold = x.get("correct_idx")
        orig_ok = bool(x.get("correct"))
        by[qt][1] += 1; by[qt][0] += int(orig_ok)

        opt_nums = [first_num(c) for c in choices]
        new_ok = orig_ok
        if x.get("pred_idx", 0) < 0 and all(o is not None for o in opt_nums) and opt_nums:
            a = answer_num(x.get("response", ""))
            if a is not None:
                ni = min(range(len(opt_nums)), key=lambda i: abs(opt_nums[i] - a))
                new_ok = (ni == gold)
                if new_ok != orig_ok:
                    changed += 1
        by_n[qt][1] += 1; by_n[qt][0] += int(new_ok)
    return by, by_n, changed

if __name__ == "__main__":
    path = sys.argv[1]
    by, by_n, changed = rescore(path)
    types = ["sound counting", "sound detection", "audio tagging",
             "apply_duration", "apply_frequency", "audio detection"]
    tot = [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]
    totn = [sum(v[0] for v in by_n.values()), sum(v[1] for v in by_n.values())]
    print(f"== {path} ==  (nearest로 바뀐 항목: {changed})")
    print(f"{'task':16s} {'exact':>14s} {'nearest':>14s}")
    print(f"{'OVERALL':16s} {100*tot[0]/tot[1]:6.2f}% ({tot[0]}/{tot[1]}) "
          f"{100*totn[0]/totn[1]:6.2f}% ({totn[0]}/{totn[1]})")
    for t in types:
        if by[t][1] == 0: continue
        c, n = by[t]; cn, nn = by_n[t]
        print(f"{t:16s} {100*c/n:6.1f}% ({c}/{n})   {100*cn/nn:6.1f}% ({cn}/{nn})")
