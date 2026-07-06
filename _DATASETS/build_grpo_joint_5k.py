"""Build joint GRPO data (AMR 2500 + Reasoning 2500 = 5000).

- AMR: sample 2500 from sft_amr_nothink_30k.json
- Reasoning: use grpo_reasoning_2500.json (already built)
- Joint: merge + shuffle
"""
import json, random

AMR_SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v6/sft_amr_nothink_30k.json"
REASONING_SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_reasoning_2500.json"
OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_joint_5k.json"

TARGET_AMR = 2500


def main():
    rng = random.Random(42)

    a = json.load(open(AMR_SRC))
    a_ann = a.get("annotation", a) if isinstance(a, dict) else a
    print(f"AMR source: {len(a_ann)}")
    amr_chosen = rng.sample(a_ann, TARGET_AMR)
    # Ensure required fields for GRPO trainer
    for s in amr_chosen:
        s["task"] = "grounding"
        s["duration"] = s.get("total_duration", s.get("duration", 0))
    print(f"AMR sampled: {len(amr_chosen)}")

    r = json.load(open(REASONING_SRC))
    r_ann = r.get("annotation", r) if isinstance(r, dict) else r
    print(f"Reasoning source: {len(r_ann)}")

    joint = amr_chosen + r_ann
    rng.shuffle(joint)
    print(f"\nJoint total: {len(joint)}")

    # Task distribution
    from collections import Counter
    cnt = Counter(s.get("task", "?") for s in joint)
    print(f"Task dist: {dict(cnt)}")

    json.dump({"annotation": joint}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
