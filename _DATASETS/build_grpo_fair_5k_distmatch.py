"""Build 5k GRPO data as a FAITHFUL down-sample of the SFT Fair distribution.

Fix for build_grpo_fair_5k.py: the old script cross-stratified by
(duration_bin x event_count_bin) with UNIFORM per-cell quota and EVENT_BINS
capped at 5. That flattened the natural count/duration distribution
(mean ~7.6 events / 34s) down to mean ~4.5 events / 23s, under-sampling the
high-count, long-audio regime that the val set (and SFT) actually emphasize.

Correct intent: keep the SFT-time Fair distribution intact, just shrink to 5k.
  - Source = the TAR (reasoning_*) portion of the SFT training data.
  - Per-subtask quota only (Fair is already subtask-balanced): 1000 each x 5.
  - Within each subtask: pure RANDOM sample -> preserves the natural
    count / duration / answer distribution. NO count/duration binning.
  - Dedup by recipe_id; same GRPO post-processing (gt_answer, task rename).
"""
import json, re, random
from collections import Counter

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/joint_tag10_tar10_1to1.json"
OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_fair_5k_distmatch.json"
TARGET_PER_SUBTASK = 1000
SUBTASKS = ["reasoning_ordering", "reasoning_position", "reasoning_counting",
            "reasoning_duration", "reasoning_presence"]


def n_events(text):
    m = re.search(r"<think>(.*?)</think>", text or "", re.DOTALL)
    if not m:
        return 0
    return len(re.findall(r"\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:", m.group(1)))


def main():
    data = json.load(open(SRC))
    ann = data.get("annotation", data) if isinstance(data, dict) else data
    print(f"src: {len(ann)}")

    # Dedup by recipe_id
    seen, deduped = set(), []
    for s in ann:
        rid = s.get("recipe_id") or s.get("path")
        if rid in seen:
            continue
        seen.add(rid)
        deduped.append(s)
    print(f"after dedup: {len(deduped)}")

    rng = random.Random(42)
    out = []
    for st in SUBTASKS:
        pool = [s for s in deduped if s.get("task") == st]
        rng.shuffle(pool)
        picks = pool[:TARGET_PER_SUBTASK]
        out.extend(picks)
        ev = [n_events(s.get("text", "")) for s in picks]
        mean_ev = sum(ev) / max(len(ev), 1)
        print(f"[{st}] pool={len(pool)} -> picked={len(picks)}  mean_events={mean_ev:.1f}")

    rng.shuffle(out)

    # GRPO post-processing (same as original)
    for s in out:
        m = re.search(r"<answer>(.*?)</answer>", s.get("text", ""), re.DOTALL)
        s["gt_answer"] = m.group(1).strip() if m else None
        s["subtask_full"] = s.get("task", "")
        s["task"] = "temporal_reasoning"
        s["duration"] = s.get("total_duration", s.get("duration", 0))

    print(f"\n=== Total: {len(out)} ===")
    print("subtask dist:", dict(Counter(s["subtask_full"] for s in out)))

    json.dump({"annotation": out}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
