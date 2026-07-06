"""Build paper-final SFT data: AMR 30k nothink + Reasoning 10k think = 40k.

- AMR: full 30,000 from sft_amr_nothink_30k.json (no filter, mirror current best SFT)
- Reasoning: 10k stratified from think 14,954
  - ordering 3,500 (35%)
  - position 3,000 (30%)
  - counting 2,000 (20%)
  - duration 1,500 (15%)
"""
import json, random, re
from collections import Counter

AMR_SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v5/amr_v5_30k.json"
REASONING_SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_train_think_answeronly_15k.json"
OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_paper_final_v5_answeronly_40k.json"

REASONING_TARGET = 10000
RATIOS = {"ordering": 0.35, "position": 0.30, "counting": 0.20, "duration": 0.15}
TASK_TO_KEY = {
    "reasoning_ordering": "ordering",
    "reasoning_position": "position",
    "reasoning_counting": "counting",
    "reasoning_duration": "duration",
}

# Strip baked format instructions from Reasoning Q (handled by by_task dispatch)
STRIP = [
    r"\s*Output the thinking process in <think>\s*</think>\s*and final answer in <answer>\s*</answer>\.\s*$",
]


def clean_q(q):
    for pat in STRIP:
        q = re.sub(pat, "", q).rstrip()
    return q


def main():
    rng = random.Random(42)

    # AMR
    a = json.load(open(AMR_SRC))
    a_ann = a.get("annotation", a) if isinstance(a, dict) else a
    print(f"AMR src: {len(a_ann)}")

    # Reasoning stratified
    r = json.load(open(REASONING_SRC))
    r_ann = r.get("annotation", r) if isinstance(r, dict) else r
    print(f"Reasoning src: {len(r_ann)}")
    by_key = {k: [] for k in RATIOS}
    for s in r_ann:
        k = TASK_TO_KEY.get(s.get("task", ""))
        if k:
            by_key[k].append(s)
    reasoning_chosen = []
    for k, ratio in RATIOS.items():
        n_want = int(round(REASONING_TARGET * ratio))
        avail = by_key[k]
        if len(avail) < n_want:
            print(f"  {k}: want {n_want}, have {len(avail)}; using all")
            chosen = avail
        else:
            chosen = rng.sample(avail, n_want)
        print(f"  {k}: {len(chosen)} (target {n_want}, avail {len(avail)})")
        reasoning_chosen.extend(chosen)

    # Strip baked Q instructions
    stripped = 0
    for s in reasoning_chosen:
        new_q = clean_q(s["Q"])
        if new_q != s["Q"]:
            s["Q"] = new_q
            stripped += 1
    print(f"Stripped baked instr from {stripped} Reasoning Q")

    # Merge
    joint = list(a_ann) + reasoning_chosen
    rng.shuffle(joint)
    print(f"\nJoint total: {len(joint)}")

    cnt = Counter(s.get("task", "?") for s in joint)
    print(f"Task dist: {dict(cnt)}")

    json.dump({"annotation": joint}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
