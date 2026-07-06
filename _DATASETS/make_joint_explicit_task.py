"""Build joint training data with explicit task dispatch.

Strips baked format instructions from Q (will be added by dataset.py:_build_prompt
based on the sample's `task` field instead).

Input:  joint_qcond_45k.json (Q has baked instruction)
Output: joint_explicit_task_45k.json (Q is pure question)
"""
import json, re
from pathlib import Path

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_qcond_45k.json"
DST = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_explicit_task_45k.json"

# Strip patterns: format instruction suffixes baked into reasoning Q
STRIP_PATTERNS = [
    r"\s*Output the thinking process in <think>\s*</think>\s*and final answer in <answer>\s*</answer>\.\s*$",
    r"\s*Output the thinking process in <think> </think> and final answer in <answer> </answer>\.\s*$",
]


def clean_q(q: str) -> str:
    out = q
    for pat in STRIP_PATTERNS:
        out = re.sub(pat, "", out).rstrip()
    return out


def main():
    data = json.load(open(SRC))
    ann = data["annotation"] if isinstance(data, dict) else data
    print(f"Loaded: {len(ann)}")

    task_counts = {}
    changed = 0
    for s in ann:
        t = s.get("task", "?")
        task_counts[t] = task_counts.get(t, 0) + 1
        new_q = clean_q(s["Q"])
        if new_q != s["Q"]:
            s["Q"] = new_q
            changed += 1

    print(f"Cleaned Q in {changed} samples")
    print("task counts:", task_counts)

    json.dump({"annotation": ann}, open(DST, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {DST}")

    # Show 2 samples each task
    seen = set()
    for s in ann:
        t = s.get("task", "?")
        if t in seen:
            continue
        seen.add(t)
        print("\n---", t, "---")
        print("Q:", s["Q"][:250])
        print("text:", s["text"][:200])


if __name__ == "__main__":
    main()
