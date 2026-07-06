"""Build GRPO data for Reasoning (2,500 stratified, gated reward).

Source: sft_mcq_v2_think_10k_paper.json (already 10-60s strict)
- ~625 per subtask group (4 groups, ~2,500 total)
- Adds gt_answer field (parsed from <answer> tag)
- Task renamed to 'temporal_reasoning' (matches dataset_grpo.SUPPORTED_TASKS)
"""
import json, random, re

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_think_10k_paper.json"
OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_reasoning_2500.json"

TARGET_PER_GROUP = 625
GROUPS = {
    "ordering": ["reasoning_ordering"],
    "position": ["reasoning_position"],
    "counting": ["reasoning_counting"],
    "duration": ["reasoning_duration"],
}


def extract_answer(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def main():
    data = json.load(open(SRC))
    ann = data.get("annotation", data) if isinstance(data, dict) else data
    print(f"Source: {len(ann)} samples")

    rng = random.Random(42)
    by_group = {g: [] for g in GROUPS}
    for s in ann:
        t = s.get("task", "")
        for g, tasks in GROUPS.items():
            if t in tasks:
                by_group[g].append(s)
                break

    out = []
    for g, samples in by_group.items():
        rng.shuffle(samples)
        chosen = samples[:TARGET_PER_GROUP]
        for s in chosen:
            gt_answer = extract_answer(s.get("text", ""))
            new = dict(s)
            new["task"] = "temporal_reasoning"          # route via dataset_grpo
            new["subtask"] = s.get("subtask", g)
            new["gt_answer"] = gt_answer
            # 'duration' field for trainer (dataset uses total_duration; copy both for safety)
            new["duration"] = s.get("total_duration", s.get("duration", 0))
            out.append(new)
        print(f"  {g}: {len(chosen)} sampled (available {len(samples)}, gt_answer parsed)")

    rng.shuffle(out)
    print(f"\nTotal GRPO data: {len(out)}")
    # Sanity: ensure all have gt_answer
    missing = sum(1 for s in out if not s.get("gt_answer"))
    print(f"missing gt_answer: {missing}")

    json.dump({"annotation": out}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")

    # Show samples
    print("\n=== Sample (per group) ===")
    seen = set()
    for s in out:
        sub = s.get("subtask", "")
        if sub in seen:
            continue
        seen.add(sub)
        print(f"\n--- {sub} (task={s['task']}) ---")
        print(f"  Q: {s['Q'][:150]}")
        print(f"  gt_answer: {s.get('gt_answer','')[:80]}")
        print(f"  text[:200]: {s.get('text','')[:200]}")
        print(f"  duration: {s.get('duration','')}")


if __name__ == "__main__":
    main()
