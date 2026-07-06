"""Build balanced 5k GRPO data from Reasoning 10k.

Stratification:
  1. Dedup by audio path (recipe_id)
  2. Per-subtask quota: 1,250 each × 4 subtasks = 5,000
  3. Duration bins (3): 5-15s / 15-30s / 30-60s — proportional within subtask
  4. Timeline event count bins (4): 2 / 3 / 4 / 5 events
  5. Answer label balance (best-effort): A/B/C/D index for MCQ choices,
     or pure value for counting

Method: cross-stratify by (subtask, duration_bin, n_events). Round-robin
pick from each cell, with answer-label rotation. Falls back to random
when a cell is empty.
"""
import json, re, random
from collections import defaultdict, Counter

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_TAR_100k/sft_ssdist_rephrased.json"
OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/grpo_fair_5k_ssdist.json"
TARGET_PER_SUBTASK = 1000  # × 5 = 5000
DUR_BINS = [(5, 15), (15, 30), (30, 60)]
EVENT_BINS = [2, 3, 4, 5]   # exact event counts


def get_dur_bin(d):
    for i, (lo, hi) in enumerate(DUR_BINS):
        if lo <= d < hi:
            return i
    return -1


def get_answer_letter(s):
    """Index A/B/C/D of gt_answer in choices. Uses 'options' field directly.
    Returns letter or 'X'."""
    choices = s.get("options")
    if choices is None or not isinstance(choices, list):
        return "X"
    m = re.search(r"<answer>(.*?)</answer>", s.get("text", ""), re.DOTALL)
    if not m:
        return "X"
    gt = m.group(1).strip()
    for i, c in enumerate(choices):
        if str(c).strip() == gt:
            return chr(ord("A") + i)
    return "X"


def count_events_from_text(text):
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if not m:
        return 0
    return len(re.findall(r"\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:", m.group(1)))


def main():
    data = json.load(open(SRC))
    ann = data.get("annotation", data) if isinstance(data, dict) else data
    print(f"src: {len(ann)}")

    # Dedup by recipe_id (also acts as audio dedupe since 1-to-1)
    seen = set()
    deduped = []
    for s in ann:
        rid = s.get("recipe_id") or s.get("path")
        if rid in seen:
            continue
        seen.add(rid)
        deduped.append(s)
    print(f"after dedup: {len(deduped)}")

    # Enrich with stratification keys
    for s in deduped:
        dur = float(s.get("total_duration", 0) or s.get("duration", 0))
        s["_dur_bin"] = get_dur_bin(dur)
        s["_n_events"] = count_events_from_text(s.get("text", ""))
        s["_answer_letter"] = get_answer_letter(s)

    # Group by (subtask, dur_bin, n_events_bin); within each, also bucket by answer letter
    SUBTASKS = ["reasoning_ordering", "reasoning_position", "reasoning_counting", "reasoning_duration", "reasoning_presence"]
    out = []
    for st in SUBTASKS:
        st_pool = [s for s in deduped if s.get("task") == st]
        target = TARGET_PER_SUBTASK
        # Build cells: dict[(dur_bin, n_events)] -> list of samples
        cells = defaultdict(list)
        for s in st_pool:
            if s["_dur_bin"] < 0:
                continue
            ev = s["_n_events"]
            ev_bin = ev if ev in EVENT_BINS else min(EVENT_BINS, key=lambda x: abs(x - ev))
            cells[(s["_dur_bin"], ev_bin)].append(s)

        # Compute per-cell quota (uniform across non-empty cells)
        non_empty_cells = [k for k, v in cells.items() if v]
        per_cell = target // max(len(non_empty_cells), 1)
        rng = random.Random(42 + hash(st) % 100)

        chosen_st = []
        leftover = []
        # Within each cell, balance by answer letter
        for cell in non_empty_cells:
            cell_samples = cells[cell]
            rng.shuffle(cell_samples)
            # Group by answer letter
            by_letter = defaultdict(list)
            for s in cell_samples:
                by_letter[s["_answer_letter"]].append(s)
            # Round-robin across letters
            picks = []
            letters = list(by_letter.keys())
            rng.shuffle(letters)
            li = 0
            while len(picks) < per_cell and any(by_letter[l] for l in letters):
                l = letters[li % len(letters)]
                if by_letter[l]:
                    picks.append(by_letter[l].pop())
                li += 1
            chosen_st.extend(picks)
            # Leftovers from this cell
            for l in by_letter:
                leftover.extend(by_letter[l])

        # If under target, pad from leftover (random)
        rng.shuffle(leftover)
        while len(chosen_st) < target and leftover:
            chosen_st.append(leftover.pop())

        chosen_st = chosen_st[:target]
        out.extend(chosen_st)

        # Print stats
        dur_dist = Counter(s["_dur_bin"] for s in chosen_st)
        ev_dist = Counter(s["_n_events"] for s in chosen_st)
        let_dist = Counter(s["_answer_letter"] for s in chosen_st)
        print(f"\n[{st}] n={len(chosen_st)}")
        print(f"  dur_bin {{0:5-15s, 1:15-30s, 2:30-60s}}: {dict(dur_dist)}")
        print(f"  n_events: {dict(ev_dist)}")
        print(f"  answer_letter: {dict(let_dist)}")

    rng = random.Random(42)
    rng.shuffle(out)

    # Clean stratification keys before saving
    for s in out:
        for k in ["_dur_bin", "_n_events", "_answer_letter"]:
            s.pop(k, None)
        # Also add gt_answer for GRPO trainer (parsed from text)
        m = re.search(r"<answer>(.*?)</answer>", s.get("text", ""), re.DOTALL)
        s["gt_answer"] = m.group(1).strip() if m else None
        # rename task to temporal_reasoning for GRPO dataset routing
        s["subtask_full"] = s.get("task", "")
        s["task"] = "temporal_reasoning"
        s["duration"] = s.get("total_duration", s.get("duration", 0))

    print(f"\n=== Total GRPO samples: {len(out)} ===")
    cnt = Counter(s.get("subtask_full", "?") for s in out)
    print(f"subtask dist: {dict(cnt)}")

    json.dump({"annotation": out}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
