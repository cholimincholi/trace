#!/usr/bin/env python3
"""Strip the baked-in format instruction from grpo_fair_5k.json's Q field.

Bug: grpo_fair_5k.json has the THINK instruction baked into each Q
("Output the thinking process in <think> </think> ..."). dataset.py's
build_prompt then *appends* another instruction at train time:
  - by_task        -> appends think instr   => think instr DOUBLED (redundant, benign)
  - by_task_nothink-> appends nothink instr => think + nothink CONTRADICTION (breaks no-think)

Fix: produce grpo_fair_5k_noinstr.json whose Q ends at the options list with
NO trailing instruction, so dataset.py can append exactly one correct
instruction per arm (think via by_task, no-think via by_task_nothink, RL-elicited
free-CoT via by_task).

Canonical grpo_fair_5k.json is left untouched (non-destructive).
"""
import json, os, re, sys

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_fair_5k.json"
DST = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_fair_5k_noinstr.json"

# Match any trailing format-instruction sentence(s) we know about, allowing
# leading whitespace/newlines and repetition.
INSTR_PATS = [
    r"Output the thinking process in <think>\s*</think> and final answer in <answer>\s*</answer>\.",
    r"Output the final answer in <answer>\s*</answer>\.",
    r"First, identify the sound events.*?<answer>\.\.\.</answer>\.",
]
TRAIL = re.compile(r"\s*(?:" + "|".join(INSTR_PATS) + r")\s*", re.S)


def strip_instr(q: str) -> str:
    # repeatedly remove any known instruction sentence anywhere it appears,
    # then tidy trailing whitespace.
    prev = None
    cur = q
    while prev != cur:
        prev = cur
        cur = TRAIL.sub(" ", cur)
    return cur.strip()


def main():
    data = json.load(open(SRC))
    items = data["annotation"] if isinstance(data, dict) and "annotation" in data else data
    n_changed = 0
    still_has = 0
    for it in items:
        q = it.get("Q", "")
        new_q = strip_instr(q)
        if new_q != q:
            n_changed += 1
        if "Output the thinking process" in new_q or "Output the final answer" in new_q:
            still_has += 1
        it["Q"] = new_q

    json.dump(data, open(DST, "w"), ensure_ascii=False, indent=2)
    print(f"items={len(items)}  changed={n_changed}  residual_instr={still_has}")
    print(f"saved -> {DST}")
    # sanity preview
    sample = items[0]["Q"]
    print("\n=== sample Q tail after strip ===")
    print(sample[-200:])


if __name__ == "__main__":
    main()
